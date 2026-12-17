use thiserror::Error;

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("invalid or unauthorized OpenRouter key (401): {0}")]
    Auth(String),
    #[error("rate limited by OpenRouter (429): {0}")]
    RateLimited(String),
    #[error("OpenRouter credits/payment required (402): {0}")]
    Credits(String),
    #[error("model error ({model}): {message}")]
    Model { model: String, message: String },
    #[error("http error ({status}): {body}")]
    Http { status: u16, body: String },
    #[error("network error: {0}")]
    Network(String),
    #[error("agent error: {0}")]
    Agent(String),
    #[error("io error: {0}")]
    Io(String),
}

pub type CoreResult<T> = Result<T, CoreError>;
