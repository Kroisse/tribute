//! Error types for Cranelift backend emission.

use derive_more::{Display, From};

pub type CompilationResult<T> = Result<T, CompilationError>;

#[derive(Clone, Display, Debug, From, PartialEq)]
#[display("{kind}")]
pub struct CompilationError {
    #[from]
    kind: Box<CompilationErrorKind>,
}

impl<E> From<E> for CompilationError
where
    CompilationErrorKind: From<E>,
{
    fn from(error: E) -> Self {
        CompilationError {
            kind: Box::new(CompilationErrorKind::from(error)),
        }
    }
}

impl CompilationError {
    pub fn type_error(msg: impl std::fmt::Display) -> Self {
        CompilationErrorKind::TypeError(msg.to_string()).into()
    }

    pub fn function_not_found(name: &str) -> Self {
        CompilationErrorKind::FunctionNotFound(name.to_string()).into()
    }

    pub fn ir_validation(msg: impl std::fmt::Display) -> Self {
        CompilationErrorKind::IrValidation(msg.to_string()).into()
    }

    pub fn codegen(msg: impl std::fmt::Display) -> Self {
        CompilationErrorKind::Codegen(msg.to_string()).into()
    }
}

#[derive(Clone, Display, Debug, PartialEq)]
pub enum CompilationErrorKind {
    #[display("Type error: {_0}")]
    TypeError(String),

    #[display("Function not found: {_0}")]
    FunctionNotFound(String),

    #[display("IR validation failed: {_0}")]
    IrValidation(String),

    #[display("Codegen error: {_0}")]
    Codegen(String),
}

impl std::error::Error for CompilationError {}
