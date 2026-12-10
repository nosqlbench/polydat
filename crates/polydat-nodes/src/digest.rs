// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Cryptographic digest and base encoding nodes.

// Alias the upstream digest types so the macro-generated
// `Sha256` / `Md5` structs don't collide.
use md5::Md5 as Md5Hasher;
use sha2::{Digest as Sha2Digest, Sha256 as Sha2_256};

// Bytes travel as native Rust types:
//   - input  Bytes:  `&[u8]` (borrow, zero-alloc)
//   - output Bytes:  `Vec<u8>` (owned, becomes `Arc<[u8]>` through the
//     `Wire` impl's `inject`)

#[polydat::polydat_node(category = Digest)]
fn sha256(input: &[u8]) -> Vec<u8> {
    let mut hasher = Sha2_256::new();
    hasher.update(input);
    hasher.finalize().to_vec()
}

#[polydat::polydat_node(category = Digest)]
fn md5(input: &[u8]) -> Vec<u8> {
    let mut hasher = Md5Hasher::new();
    hasher.update(input);
    hasher.finalize().to_vec()
}

#[polydat::polydat_node(category = Digest)]
fn to_base64(input: &[u8]) -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(input)
}

/// The bytes a standard base64 text encodes, or `None` for text that
/// is not base64 (none_semantics.md, "Nodes that answer None"): it
/// encodes no bytes, which is not the empty byte string the empty text
/// encodes.
#[polydat::polydat_node(category = Digest)]
fn from_base64(input: &str) -> Option<Vec<u8>> {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.decode(input).ok()
}

#[polydat::polydat_node(category = Digest)]
fn to_base32(input: &[u8]) -> String {
    data_encoding::BASE32.encode(input)
}

/// The bytes a base32 text encodes, or `None` for text that is not
/// base32, as `from_base64` answers.
#[polydat::polydat_node(category = Digest)]
fn from_base32(input: &str) -> Option<Vec<u8>> {
    data_encoding::BASE32.decode(input.as_bytes()).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use polydat::ast::{PolydatNode, Value};

    #[test]
    fn sha256_known() {
        let node = Sha256::default();
        let mut out = [Value::None];
        // SHA-256 of empty string
        node.eval(&[Value::Bytes(vec![].into())], &mut out[..]);
        let bytes = out[0].as_bytes();
        assert_eq!(bytes.len(), 32);
        // Known hash of empty: e3b0c44298fc1c14...
        assert_eq!(bytes[0], 0xe3);
        assert_eq!(bytes[1], 0xb0);
    }

    #[test]
    fn sha256_deterministic() {
        let node = Sha256::default();
        let mut out1 = [Value::None];
        let mut out2 = [Value::None];
        let input = Value::Bytes(b"hello world".to_vec().into());
        node.eval(std::slice::from_ref(&input), &mut out1);
        node.eval(&[input], &mut out2);
        assert_eq!(out1[0].as_bytes(), out2[0].as_bytes());
    }

    #[test]
    fn md5_known() {
        let node = Md5::default();
        let mut out = [Value::None];
        node.eval(&[Value::Bytes(vec![].into())], &mut out[..]);
        let bytes = out[0].as_bytes();
        assert_eq!(bytes.len(), 16);
        // Known MD5 of empty: d41d8cd98f00b204...
        assert_eq!(bytes[0], 0xd4);
    }

    #[test]
    fn base64_roundtrip() {
        let enc = ToBase64::default();
        let dec = FromBase64::default();
        let mut mid = [Value::None];
        let mut out = [Value::None];
        let input = vec![0xDE, 0xAD, 0xBE, 0xEF, 0x42];
        enc.eval(&[Value::Bytes(input.clone().into())], &mut mid[..]);
        dec.eval(&[mid[0].clone()], &mut out);
        assert_eq!(out[0].as_bytes(), &input);
        dec.eval(&[Value::Str("not base64?".into())], &mut out);
        assert_eq!(out[0], Value::None, "text that is not base64");
        dec.eval(&[Value::Str("".into())], &mut out);
        assert_eq!(
            out[0].as_bytes(),
            &[] as &[u8],
            "the empty text is no bytes"
        );
    }

    #[test]
    fn base32_roundtrip() {
        let enc = ToBase32::default();
        let dec = FromBase32::default();
        let mut mid = [Value::None];
        let mut out = [Value::None];
        let input = vec![0xDE, 0xAD, 0xBE, 0xEF, 0x42];
        enc.eval(&[Value::Bytes(input.clone().into())], &mut mid[..]);
        dec.eval(&[mid[0].clone()], &mut out);
        assert_eq!(out[0].as_bytes(), &input);
        dec.eval(&[Value::Str("not base32?".into())], &mut out);
        assert_eq!(out[0], Value::None, "text that is not base32");
    }
}
