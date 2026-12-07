//! MNIST IDX files.
pub fn images(bytes: &[u8]) -> Vec<Vec<f32>> {
    assert_eq!(u32::from_be_bytes(bytes[0..4].try_into().unwrap()), 0x803);
    let n = u32::from_be_bytes(bytes[4..8].try_into().unwrap()) as usize;
    (0..n).map(|i| bytes[16 + i * 784..16 + (i + 1) * 784].iter().map(|&b| b as f32 / 255.0).collect()).collect()
}

pub fn labels(bytes: &[u8]) -> Vec<u8> {
    assert_eq!(u32::from_be_bytes(bytes[0..4].try_into().unwrap()), 0x801);
    bytes[8..].to_vec()
}
