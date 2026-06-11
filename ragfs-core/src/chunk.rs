use chrono::Utc;
use rkyv_derive::{Archive, Deserialize, Serialize};
use serde::{Deserialize as SerdeDeserialize, Serialize as SerdeSerialize};
use uuid::Uuid;

#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Hash,
    SerdeSerialize,
    SerdeDeserialize,
    Archive,
    Serialize,
    Deserialize,
)]
pub struct ChunkId {
    pub file_uuid: Uuid,
    pub version: u32,
}

impl ChunkId {
    pub fn new(file_uuid: Uuid, version: u32) -> Self {
        Self { file_uuid, version }
    }

    pub fn initial(file_uuid: Uuid) -> Self {
        Self {
            file_uuid,
            version: 0,
        }
    }

    pub fn file_uuid(&self) -> Uuid {
        self.file_uuid
    }

    pub fn version(&self) -> u32 {
        self.version
    }

    pub fn bump_version(&self) -> Self {
        Self {
            file_uuid: self.file_uuid,
            version: self.version.saturating_add(1),
        }
    }

    pub fn from_str_opt(s: &str) -> Option<Self> {
        let (uuid_str, version_str) = s.rsplit_once(':')?;
        let file_uuid = Uuid::parse_str(uuid_str).ok()?;
        let version = version_str.parse().ok()?;
        Some(Self { file_uuid, version })
    }
}

impl std::fmt::Display for ChunkId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}:{}", self.file_uuid, self.version)
    }
}

#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Default,
    SerdeSerialize,
    SerdeDeserialize,
    Archive,
    Serialize,
    Deserialize,
)]
#[repr(u8)]
pub enum MemoryType {
    #[default]
    Note,
    Fact,
}

impl MemoryType {
    pub fn as_str(&self) -> &'static str {
        match self {
            MemoryType::Note => "note",
            MemoryType::Fact => "fact",
        }
    }

    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s {
            "note" => Some(MemoryType::Note),
            "fact" => Some(MemoryType::Fact),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, SerdeSerialize, SerdeDeserialize, Archive, Serialize, Deserialize)]
pub struct ChunkMetadata {
    pub tenant_id: String,
    pub user_id: String,
    pub file_path: String,
    pub timestamp: i64,
    pub expires_at: i64,
    #[serde(default)]
    pub session_id: Option<String>,
    #[serde(default)]
    pub memory_type: Option<MemoryType>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub file_mtime: Option<u64>,
}

impl ChunkMetadata {
    pub fn new(
        tenant_id: String,
        user_id: String,
        file_path: String,
        session_id: Option<String>,
        ttl_seconds: i64,
    ) -> Self {
        let now = Utc::now();
        let expires = now + chrono::Duration::seconds(ttl_seconds);
        Self {
            tenant_id,
            user_id,
            file_path,
            timestamp: now.timestamp(),
            expires_at: expires.timestamp(),
            session_id,
            memory_type: None,
            tags: vec![],
            file_mtime: None,
        }
    }

    pub fn with_memory_type(mut self, memory_type: MemoryType) -> Self {
        self.memory_type = Some(memory_type);
        self
    }

    pub fn with_tags(mut self, tags: Vec<String>) -> Self {
        self.tags = tags;
        self
    }

    pub fn with_file_mtime(mut self, file_mtime: u64) -> Self {
        self.file_mtime = Some(file_mtime);
        self
    }
}

#[derive(Debug, Clone, SerdeSerialize, SerdeDeserialize, Archive, Serialize, Deserialize)]
pub struct Chunk {
    pub id: ChunkId,
    pub content: String,
    pub metadata: ChunkMetadata,
}

impl Chunk {
    pub fn new(file_uuid: Uuid, version: u32, content: String, metadata: ChunkMetadata) -> Self {
        Self {
            id: ChunkId::new(file_uuid, version),
            content,
            metadata,
        }
    }

    pub fn initial(file_uuid: Uuid, content: String, metadata: ChunkMetadata) -> Self {
        Self {
            id: ChunkId::initial(file_uuid),
            content,
            metadata,
        }
    }
}

pub fn serialize_chunk(chunk: &Chunk) -> Vec<u8> {
    rkyv::to_bytes::<rkyv::rancor::Panic>(chunk)
        .expect("chunk serialization failed")
        .into_vec()
}

/// # Safety
///
/// The bytes must be a valid archive of a `Chunk` produced by `serialize_chunk`.
pub unsafe fn deserialize_chunk(bytes: &[u8]) -> Chunk {
    unsafe {
        rkyv::api::high::from_bytes_unchecked::<Chunk, rkyv::rancor::Panic>(bytes)
            .expect("chunk deserialization failed")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_chunk_id_roundtrip() {
        let uuid = Uuid::new_v4();
        let id = ChunkId::new(uuid, 5);
        let chunk = Chunk::new(
            uuid,
            5,
            "test".to_string(),
            ChunkMetadata::new("t".into(), "u".into(), "/p".into(), None, 86400),
        );
        let bytes = serialize_chunk(&chunk);
        let restored = unsafe { deserialize_chunk(&bytes) };
        assert_eq!(restored.id, id);
        assert_eq!(restored.content, "test");
    }

    #[test]
    fn test_chunk_id_bump() {
        let uuid = Uuid::new_v4();
        let id = ChunkId::initial(uuid);
        let bumped = id.bump_version();
        assert_eq!(bumped.file_uuid, uuid);
        assert_eq!(bumped.version, 1);
    }

    #[test]
    fn test_memory_type_serde() {
        let note = MemoryType::Note;
        let chunk = Chunk::new(
            Uuid::new_v4(),
            0,
            "".into(),
            ChunkMetadata::new("t".into(), "u".into(), "p".into(), None, 86400)
                .with_memory_type(note),
        );
        let bytes = serialize_chunk(&chunk);
        let restored = unsafe { deserialize_chunk(&bytes) };
        assert_eq!(restored.metadata.memory_type, Some(MemoryType::Note));
    }
}
