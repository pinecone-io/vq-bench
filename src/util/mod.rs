//! Shared infrastructure used across primitives: byte/bit [`coding`] and fixed
//! scalar-quantizer [`codebooks`].

pub(crate) mod codebooks;
pub(crate) mod coding;
pub(crate) mod manifold_gate;
#[cfg(test)]
pub(crate) mod testing;
