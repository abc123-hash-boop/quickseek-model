//! Shared embedding types and similarity primitives for QuickSeek AI.
//!
//! The ONNX execution adapter is intentionally kept behind the `Encoder`
//! trait so the search core does not depend on a particular inference API.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Expected output dimension of paraphrase-multilingual-MiniLM-L12-v2.
pub const MINILM_EMBEDDING_DIM: usize = 384;

/// Identifies the model package and its sentence-embedding behavior.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EncoderConfig {
    pub model_id: String,
    pub revision: String,
    pub embedding_dimension: usize,
    pub max_sequence_length: usize,
    pub pooling: Pooling,
    pub normalize_embeddings: bool,
}

impl EncoderConfig {
    pub fn multilingual_minilm(revision: impl Into<String>) -> Self {
        Self {
            model_id: "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2".into(),
            revision: revision.into(),
            embedding_dimension: MINILM_EMBEDDING_DIM,
            max_sequence_length: 128,
            pooling: Pooling::MaskedMean,
            normalize_embeddings: true,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Pooling {
    /// Mean-pool token embeddings while excluding padding tokens.
    MaskedMean,
}

/// A single dense sentence embedding.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Embedding(pub Vec<f32>);

#[derive(Debug, Error, PartialEq)]
pub enum EmbeddingError {
    #[error("embedding dimensions differ: {left} vs {right}")]
    DimensionMismatch { left: usize, right: usize },
    #[error("embedding is empty")]
    Empty,
    #[error("embedding contains a non-finite value")]
    NonFinite,
    #[error("embedding has zero magnitude")]
    ZeroMagnitude,
}

/// Implemented by the platform-specific ONNX Runtime adapter.
pub trait Encoder: Send + Sync {
    fn encode(&self, texts: &[String]) -> Result<Vec<Embedding>, Box<dyn std::error::Error + Send + Sync>>;
}

/// Cosine similarity for two vectors. The runtime should store normalized
/// embeddings, but this function also handles unnormalized input safely.
pub fn cosine_similarity(left: &Embedding, right: &Embedding) -> Result<f32, EmbeddingError> {
    if left.0.is_empty() || right.0.is_empty() {
        return Err(EmbeddingError::Empty);
    }
    if left.0.len() != right.0.len() {
        return Err(EmbeddingError::DimensionMismatch {
            left: left.0.len(),
            right: right.0.len(),
        });
    }
    if left.0.iter().chain(right.0.iter()).any(|v| !v.is_finite()) {
        return Err(EmbeddingError::NonFinite);
    }

    let dot: f32 = left.0.iter().zip(&right.0).map(|(a, b)| a * b).sum();
    let left_norm = left.0.iter().map(|v| v * v).sum::<f32>().sqrt();
    let right_norm = right.0.iter().map(|v| v * v).sum::<f32>().sqrt();
    if left_norm == 0.0 || right_norm == 0.0 {
        return Err(EmbeddingError::ZeroMagnitude);
    }
    Ok((dot / (left_norm * right_norm)).clamp(-1.0, 1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multilingual_minilm_defaults_match_model_card() {
        let config = EncoderConfig::multilingual_minilm("pinned-revision");
        assert_eq!(config.embedding_dimension, 384);
        assert_eq!(config.max_sequence_length, 128);
        assert_eq!(config.pooling, Pooling::MaskedMean);
        assert!(config.normalize_embeddings);
    }

    #[test]
    fn cosine_similarity_handles_identical_vectors() {
        let a = Embedding(vec![1.0, 2.0, 3.0]);
        assert!((cosine_similarity(&a, &a).unwrap() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn cosine_similarity_rejects_dimension_mismatch() {
        let a = Embedding(vec![1.0, 2.0]);
        let b = Embedding(vec![1.0]);
        assert_eq!(
            cosine_similarity(&a, &b),
            Err(EmbeddingError::DimensionMismatch { left: 2, right: 1 })
        );
    }
}
