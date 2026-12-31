use crate::scheduler::{Job, Metrics, Part};
use anyhow::{Result, bail, ensure};
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, State},
    http::StatusCode,
    response::{
        IntoResponse, Response, Sse,
        sse::{Event, KeepAlive},
    },
    routing::{get, post},
};
use serde_json::{Value, json};
use std::{
    convert::Infallible,
    net::SocketAddr,
    sync::{Arc, Mutex},
    time::SystemTime,
};
use tokio::sync::mpsc;
use tokio_stream::{StreamExt, wrappers::ReceiverStream};
use uuid::Uuid;

const MODEL: &str = "Qwen3.8-27B-FP8";

fn content(value: &Value) -> Result<String> {
    match value {
        Value::String(text) => Ok(text.clone()),
        Value::Array(parts) => parts
            .iter()
            .map(|part| {
                part["text"]
                    .as_str()
                    .ok_or_else(|| anyhow::anyhow!("only text input is supported"))
            })
            .collect::<Result<Vec<_>>>()
            .map(|parts| parts.join("\n")),
        _ => bail!("expected text content"),
    }
}

fn prompt(request: &Value) -> Result<Value> {
    ensure!(
        request["previous_response_id"].is_null(),
        "send full history instead of previous_response_id"
    );
    ensure!(
        request["temperature"].as_f64().unwrap_or(0.0) == 0.0,
        "only greedy decoding is supported"
    );
    let mut instructions = Vec::new();
    if let Some(text) = request["instructions"].as_str() {
        instructions.push(text.to_owned());
    }
    let mut messages = Vec::new();
    match &request["input"] {
        Value::String(text) => messages.push(json!({"role":"user","content":text})),
        Value::Array(items) => {
            for item in items {
                match item["type"].as_str().unwrap_or("message") {
                    "message" => {
                        let text = content(&item["content"])?;
                        match item["role"].as_str() {
                            Some("system" | "developer") => instructions.push(text),
                            Some(role @ ("user" | "assistant")) => {
                                messages.push(json!({"role":role,"content":text}))
                            }
                            _ => bail!("unsupported message role"),
                        }
                    }
                    "function_call" | "custom_tool_call" => {
                        let arguments: Value = if item["type"] == "custom_tool_call" {
                            json!({"input":item["input"]})
                        } else {
                            serde_json::from_str(item["arguments"].as_str().unwrap_or("{}"))?
                        };
                        messages.push(json!({"role":"assistant","content":"","tool_calls":[{
                        "function":{"name":item["name"],"arguments":arguments}}]}));
                    }
                    "function_call_output" | "custom_tool_call_output" => {
                        messages.push(json!({"role":"tool","content":content(&item["output"])?}));
                    }
                    "reasoning" => (),
                    kind => bail!("unsupported input item: {kind}"),
                }
            }
        }
        _ => bail!("input must be a string or an array"),
    }
    ensure!(
        messages.iter().any(|item| item["role"] == "user"),
        "missing user message"
    );
    if !instructions.is_empty() {
        messages.insert(
            0,
            json!({"role":"system","content":instructions.join("\n\n")}),
        );
    }
    let mut tools = Vec::new();
    if let Some(list) = request["tools"]
        .as_array()
        .filter(|_| request["tool_choice"] != "none")
    {
        for tool in list {
            let parameters = match tool["type"].as_str() {
                Some("function") => tool["parameters"].clone(),
                Some("custom") => {
                    json!({"type":"object","properties":{"input":{"type":"string"}},"required":["input"]})
                }
                _ => continue,
            };
            tools.push(json!({"type":"function","function":{"name":tool["name"],
                "description":tool["description"],"parameters":parameters}}));
        }
    }
    Ok(json!({"messages":messages,"tools":tools}))
}

fn tool_item(xml: &str, request: &Value) -> Result<Value> {
    let (name, mut rest) = xml
        .trim()
        .strip_prefix("<function=")
        .and_then(|text| text.split_once('>'))
        .ok_or_else(|| anyhow::anyhow!("malformed Qwen tool call"))?;
    let tool = request["tools"]
        .as_array()
        .and_then(|tools| tools.iter().find(|tool| tool["name"] == name))
        .ok_or_else(|| anyhow::anyhow!("unknown tool {name}"))?;
    let mut arguments = json!({});
    while let Some((_, suffix)) = rest.split_once("<parameter=") {
        let (key, suffix) = suffix
            .split_once('>')
            .ok_or_else(|| anyhow::anyhow!("missing parameter name"))?;
        let (value, suffix) = suffix
            .split_once("</parameter>")
            .ok_or_else(|| anyhow::anyhow!("unterminated parameter"))?;
        let value = value.strip_prefix('\n').unwrap_or(value);
        let value = value.strip_suffix('\n').unwrap_or(value);
        arguments[key] = if tool["type"] == "custom"
            || tool["parameters"]["properties"][key]["type"] == "string"
        {
            json!(value)
        } else {
            serde_json::from_str(value).unwrap_or_else(|_| json!(value))
        };
        rest = suffix;
    }
    let id = Uuid::new_v4().simple().to_string();
    let mut item = json!({"id":format!("fc_{id}"),"call_id":format!("call_{id}"),"name":name,"status":"completed"});
    if tool["type"] == "custom" {
        item["type"] = json!("custom_tool_call");
        item["input"] = arguments["input"].clone();
    } else {
        item["type"] = json!("function_call");
        item["arguments"] = json!(arguments.to_string());
    }
    Ok(item)
}

struct Output {
    events: Option<mpsc::Sender<Value>>,
    sequence: usize,
    items: Vec<Value>,
    text: String,
    message_id: String,
}

impl Output {
    async fn send(&mut self, kind: &str, mut data: Value) -> Result<()> {
        if let Some(events) = &self.events {
            data["type"] = json!(kind);
            data["sequence_number"] = json!(self.sequence);
            self.sequence += 1;
            events.send(data).await?;
        }
        Ok(())
    }

    async fn text(&mut self, delta: String) -> Result<()> {
        if delta.is_empty() {
            return Ok(());
        }
        let index = self.items.len();
        if self.text.is_empty() {
            self.message_id = format!("msg_{}", Uuid::new_v4().simple());
            self.send("response.output_item.added", json!({"output_index":index,"item":{
                "type":"message","role":"assistant","id":self.message_id,"status":"in_progress","content":[]}})).await?;
            self.send(
                "response.content_part.added",
                json!({"item_id":self.message_id,"output_index":index,"content_index":0,
                "part":{"type":"output_text","text":"","annotations":[]}}),
            )
            .await?;
        }
        self.text.push_str(&delta);
        self.send(
            "response.output_text.delta",
            json!({"item_id":self.message_id,"output_index":index,"content_index":0,"delta":delta}),
        )
        .await
    }

    async fn finish_text(&mut self) -> Result<()> {
        if self.text.is_empty() {
            return Ok(());
        }
        let index = self.items.len();
        let text = std::mem::take(&mut self.text);
        let part = json!({"type":"output_text","text":text,"annotations":[]});
        self.send(
            "response.output_text.done",
            json!({"item_id":self.message_id,"output_index":index,"content_index":0,"text":text}),
        )
        .await?;
        self.send(
            "response.content_part.done",
            json!({"item_id":self.message_id,"output_index":index,"content_index":0,"part":part}),
        )
        .await?;
        let message = json!({"id":self.message_id,"type":"message","role":"assistant","content":[part],"status":"completed"});
        self.send(
            "response.output_item.done",
            json!({"output_index":index,"item":message}),
        )
        .await?;
        self.items.push(message);
        Ok(())
    }

    async fn tool(&mut self, item: Value) -> Result<()> {
        self.finish_text().await?;
        let index = self.items.len();
        let mut start = item.clone();
        let field = if item["type"] == "function_call" {
            "arguments"
        } else {
            "input"
        };
        start[field] = json!("");
        start["status"] = json!("in_progress");
        self.send(
            "response.output_item.added",
            json!({"output_index":index,"item":start}),
        )
        .await?;
        let prefix = format!("response.{}_{field}", item["type"].as_str().unwrap());
        self.send(
            &format!("{prefix}.delta"),
            json!({"item_id":item["id"],"output_index":index,"delta":item[field]}),
        )
        .await?;
        self.send(
            &format!("{prefix}.done"),
            json!({"item_id":item["id"],"output_index":index,(field):item[field]}),
        )
        .await?;
        self.send(
            "response.output_item.done",
            json!({"output_index":index,"item":item}),
        )
        .await?;
        self.items.push(item);
        Ok(())
    }

    async fn run(&mut self, mut parts: mpsc::Receiver<Part>, request: Value) -> Result<Value> {
        let mut response = json!({"id":format!("resp_{}", Uuid::new_v4().simple()),"object":"response",
            "created_at":SystemTime::now().duration_since(SystemTime::UNIX_EPOCH)?.as_secs(),
            "model":MODEL,"status":"in_progress","output":[],"error":null,"incomplete_details":null});
        self.send("response.created", json!({"response":response}))
            .await?;
        self.send("response.in_progress", json!({"response":response}))
            .await?;
        let mut input_tokens = 0;
        while let Some(part) = parts.recv().await {
            match part {
                Part::Start {
                    input,
                    cached,
                    tier,
                } => {
                    input_tokens = input;
                    response["usage"] = json!({"input_tokens":input,"input_tokens_details":{"cached_tokens":cached},
                        "output_tokens_details":{"reasoning_tokens":0}});
                    response["metadata"] = json!({"cache_tier":tier});
                }
                Part::Text(delta) => self.text(delta).await?,
                Part::Tool(xml) => self.tool(tool_item(&xml, &request)?).await?,
                Part::Error(message) => bail!(message),
                Part::End { count, truncated } => {
                    self.finish_text().await?;
                    response["output"] = json!(self.items);
                    response["usage"]["output_tokens"] = json!(count);
                    response["usage"]["total_tokens"] = json!(input_tokens + count);
                    let status = if truncated { "incomplete" } else { "completed" };
                    response["status"] = json!(status);
                    if truncated {
                        response["incomplete_details"] = json!({"reason":"max_output_tokens"});
                    }
                    self.send(&format!("response.{status}"), json!({"response":response}))
                        .await?;
                    return Ok(response);
                }
            }
        }
        bail!("generation interrupted")
    }
}

fn error(status: StatusCode, message: &str) -> Response {
    (
        status,
        Json(json!({"error":{"message":message,"type":"invalid_request_error"}})),
    )
        .into_response()
}

async fn respond(State(queue): State<mpsc::Sender<Job>>, Json(request): Json<Value>) -> Response {
    let prompt = match prompt(&request) {
        Ok(data) => data.to_string(),
        Err(err) => return error(StatusCode::BAD_REQUEST, &err.to_string()),
    };
    let limit = request["max_output_tokens"].as_u64().unwrap_or(4096) as usize;
    if limit == 0 {
        return error(
            StatusCode::BAD_REQUEST,
            "max_output_tokens must be positive",
        );
    }
    let (output, parts) = mpsc::channel(128);
    if queue
        .try_send(Job {
            prompt,
            limit,
            output,
        })
        .is_err()
    {
        return error(
            StatusCode::SERVICE_UNAVAILABLE,
            "queue full or worker unavailable",
        );
    }
    let mut writer = Output {
        events: None,
        sequence: 0,
        items: Vec::new(),
        text: String::new(),
        message_id: String::new(),
    };
    if request["stream"] != true {
        return match writer.run(parts, request).await {
            Ok(body) => Json(body).into_response(),
            Err(err) => error(StatusCode::BAD_REQUEST, &err.to_string()),
        };
    }
    let (events, receiver) = mpsc::channel::<Value>(64);
    writer.events = Some(events.clone());
    tokio::spawn(async move {
        tokio::select! {
            _ = events.closed() => (),
            result = writer.run(parts,request) => if let Err(err) = result {
                let _ = writer.send("error", json!({"code":"generation_error","message":err.to_string()})).await;
            }
        }
    });
    let stream = ReceiverStream::new(receiver).map(|data| {
        Ok::<_, Infallible>(
            Event::default()
                .event(data["type"].as_str().unwrap())
                .data(data.to_string()),
        )
    });
    Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response()
}

pub async fn serve(
    addr: SocketAddr,
    queue: mpsc::Sender<Job>,
    metrics: Arc<Mutex<Metrics>>,
) -> Result<()> {
    let app = Router::new()
        .route("/health",get(|| async {"ok"}))
        .route("/metrics",get(move || async move {Json(metrics.lock().unwrap().clone())}))
        .route("/v1/models",get(|| async {Json(json!({"object":"list","data":[{"id":MODEL,"object":"model","owned_by":"local"}]}))}))
        .route("/v1/responses",post(respond))
        .layer(DefaultBodyLimit::max(16 << 20))
        .with_state(queue);
    let listener = tokio::net::TcpListener::bind(addr).await?;
    eprintln!("Listening on {addr}");
    axum::serve(listener, app).await?;
    Ok(())
}
