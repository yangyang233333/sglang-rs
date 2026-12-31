use anyhow::{Result, anyhow};
use minijinja::{Environment, context};
use std::{fs, path::Path};
use tokenizers::Tokenizer;

pub struct Chat {
    tokenizer: Tokenizer,
    templates: Environment<'static>,
}

impl Chat {
    pub fn load(path: &Path) -> Result<Self> {
        let tokenizer =
            Tokenizer::from_file(path.join("tokenizer.json")).map_err(|err| anyhow!("{err}"))?;
        let mut templates = Environment::new();
        // Hugging Face's generation tags annotate training spans; render the
        // same whitespace without adding training metadata to inference text.
        let source = fs::read_to_string(path.join("chat_template.jinja"))?
            .replace("{%- generation %}", "{%- if true %}")
            .replace("{%- endgeneration %}", "{%- endif %}")
            .replace(
                "content.startswith('<tool_response>')",
                "content[:15] == '<tool_response>'",
            )
            .replace(
                "content.endswith('</tool_response>')",
                "content[-16:] == '</tool_response>'",
            );
        templates.add_function(
            "raise_exception",
            |message: String| -> Result<String, minijinja::Error> {
                Err(minijinja::Error::new(
                    minijinja::ErrorKind::InvalidOperation,
                    message,
                ))
            },
        );
        templates.add_template_owned("qwen", source)?;
        Ok(Self {
            tokenizer,
            templates,
        })
    }

    pub fn encode(&self, prompt: &str) -> Result<Vec<u32>> {
        let data: serde_json::Value = serde_json::from_str(prompt)?;
        let text = self.templates.get_template("qwen")?.render(context! {
            messages => &data["messages"], tools => &data["tools"],
            enable_thinking => false, add_generation_prompt => true,
        })?;
        Ok(self
            .tokenizer
            .encode(text, false)
            .map_err(|err| anyhow!("{err}"))?
            .get_ids()
            .to_vec())
    }

    pub fn decode(&self, tokens: &[u32]) -> Result<String> {
        self.tokenizer
            .decode(tokens, false)
            .map_err(|err| anyhow!("{err}"))
    }
}
