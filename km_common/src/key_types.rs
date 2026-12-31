use crate::crypto;
use crate::crypto::{PublicKey, secret_box};
use crate::protected_mem::Vault;
use crate::proto::{AeadAlgorithm, HpkeAlgorithm, KdfAlgorithm, KemAlgorithm};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};
use uuid::Uuid;

// Process-wide KEM algorithm allowlist. X25519 is enabled by default;
// X-Wing (`KEM_ALGORITHM_MLKEM768_X25519`) is disabled until explicitly enabled at startup.
static ALLOW_X25519: AtomicBool = AtomicBool::new(true);
static ALLOW_XWING: AtomicBool = AtomicBool::new(false);

/// Returns whether `kem` is currently enabled by the process-wide KEM allowlist.
pub fn is_kem_algorithm_allowed(kem: KemAlgorithm) -> bool {
    match kem {
        KemAlgorithm::DhkemX25519HkdfSha256 => ALLOW_X25519.load(Ordering::Relaxed),
        KemAlgorithm::Mlkem768X25519 => ALLOW_XWING.load(Ordering::Relaxed),
        KemAlgorithm::Unspecified => false,
    }
}

/// Enables or disables `kem` in the process-wide KEM allowlist.
pub fn set_kem_algorithm_allowed(kem: KemAlgorithm, allowed: bool) -> Result<(), crate::Status> {
    match kem {
        KemAlgorithm::DhkemX25519HkdfSha256 => {
            ALLOW_X25519.store(allowed, Ordering::Relaxed);
            Ok(())
        }
        KemAlgorithm::Mlkem768X25519 => {
            ALLOW_XWING.store(allowed, Ordering::Relaxed);
            Ok(())
        }
        KemAlgorithm::Unspecified => Err(crate::Status::UnsupportedAlgorithm),
    }
}

/// Serializes tests that mutate the process-wide KEM allowlist and restores the previous state on drop.
#[cfg(any(test, feature = "test-utils"))]
pub struct AllowlistTestGuard {
    _lock: std::sync::MutexGuard<'static, ()>,
    prev_x25519: bool,
    prev_xwing: bool,
}

#[cfg(any(test, feature = "test-utils"))]
impl AllowlistTestGuard {
    pub fn with_xwing_enabled(enabled: bool) -> Self {
        static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev_x25519 = ALLOW_X25519.load(Ordering::Relaxed);
        let prev_xwing = ALLOW_XWING.swap(enabled, Ordering::Relaxed);
        Self {
            _lock: lock,
            prev_x25519,
            prev_xwing,
        }
    }
}

#[cfg(any(test, feature = "test-utils"))]
impl Drop for AllowlistTestGuard {
    fn drop(&mut self) {
        ALLOW_X25519.store(self.prev_x25519, Ordering::Relaxed);
        ALLOW_XWING.store(self.prev_xwing, Ordering::Relaxed);
    }
}

#[cfg(not(test))]
const REAPER_INTERVAL_SECS: u64 = 60;
#[cfg(test)]
const REAPER_INTERVAL_SECS: u64 = 1;

/// Represents the purpose of the Key and its associated algorithms.
#[derive(Clone, Debug)]
pub enum KeySpec {
    /// Represents the composite key used by the Key Protection Service for the decaps-and-encrypt flow.
    KemWithBindingPub {
        /// The KEM and binding public keys share the same algorithm suite.
        algo: HpkeAlgorithm,
        /// The KEM public key
        kem_public_key: PublicKey,
        /// Binding public key for HPKE encrypt after decaps
        binding_public_key: PublicKey,
    },
    Binding {
        algo: HpkeAlgorithm,
        /// The Binding key-pair
        binding_public_key: PublicKey,
    },
}

/// Internal Rust struct to hold the Key Metadata
#[derive(Clone, Debug)]
pub struct KeyMetadata {
    /// UUID key handle for internal tracking
    pub id: Uuid,
    pub created_at: Instant,
    /// TTL-bound deletion time
    pub delete_after: Instant,
    /// (non-secret) Cryptographic material
    pub spec: KeySpec,
}

/// Internal struct to hold the Key Metadata and the secret key material.
#[derive(Debug)]
pub struct KeyRecord {
    pub meta: KeyMetadata,
    /// memfd_secrets backed secret key-material
    private_key: Vault,
}

pub type KeyHandle = Uuid;

/// Thread-safe registry for storing encryption keys.
#[derive(Default, Clone)]
pub struct KeyRegistry {
    keys: Arc<RwLock<HashMap<KeyHandle, Arc<KeyRecord>>>>,
}

impl KeyRegistry {
    pub fn add_key(&self, record: KeyRecord) {
        let mut keys = self.keys.write().unwrap();
        keys.insert(record.meta.id, Arc::new(record));
    }

    pub fn remove_key(&self, id: &KeyHandle) -> Option<Arc<KeyRecord>> {
        let mut keys = self.keys.write().unwrap();
        keys.remove(id)
    }

    pub fn remove_all_keys(&self) {
        let mut keys = self.keys.write().unwrap();
        keys.clear();
    }

    pub fn get_key(&self, id: &KeyHandle) -> Option<Arc<KeyRecord>> {
        let keys = self.keys.read().unwrap();
        keys.get(id).and_then(|record| {
            if record.meta.delete_after > Instant::now() {
                Some(Arc::clone(record))
            } else {
                None
            }
        })
    }

    /// Spawns a background reaper thread to walk through the KeyRegistry every 60s and sanitize expired keys.
    pub fn start_reaper(
        &self,
        stop_signal: Arc<std::sync::atomic::AtomicBool>,
    ) -> std::thread::JoinHandle<()> {
        let keys_clone = Arc::clone(&self.keys);
        std::thread::spawn(move || {
            loop {
                std::thread::sleep(Duration::from_secs(REAPER_INTERVAL_SECS));
                if stop_signal.load(std::sync::atomic::Ordering::Relaxed) {
                    break;
                }
                let now = Instant::now();
                if let Ok(mut keys) = keys_clone.write() {
                    keys.retain(|_, key| key.meta.delete_after > now);
                }
            }
        })
    }

    /// Lists all Keys with pagination support.
    pub fn list_all_keys(&self, offset: usize, limit: usize) -> (Vec<KeyMetadata>, usize) {
        let keys = self.keys.read().unwrap();
        let now = Instant::now();
        let mut refs: Vec<&Arc<KeyRecord>> = keys
            .values()
            .filter(|record| record.meta.delete_after > now)
            .collect();
        let total_count = refs.len();

        // Sort for stable pagination: created_at, then id
        refs.sort_by(|a, b| {
            a.meta
                .created_at
                .cmp(&b.meta.created_at)
                .then(a.meta.id.cmp(&b.meta.id))
        });

        let page = refs
            .into_iter()
            .skip(offset)
            .take(limit)
            .map(|r| r.meta.clone())
            .collect();

        (page, total_count)
    }
}

impl KeyRecord {
    /// Returns the private key material reconstructed for the key's KEM algorithm.
    pub fn get_private_key(&self) -> Result<crypto::PrivateKey, crate::Status> {
        let algo = match &self.meta.spec {
            KeySpec::KemWithBindingPub { algo, .. } | KeySpec::Binding { algo, .. } => algo,
        };
        let kem =
            KemAlgorithm::try_from(algo.kem).map_err(|_| crate::Status::UnsupportedAlgorithm)?;
        crypto::PrivateKey::from_secret(kem, self.private_key.get_secret())
    }

    /// Creates a new long-term Binding key.
    pub fn create_binding_key(
        algo: HpkeAlgorithm,
        expiry: Duration,
    ) -> Result<Self, crate::Status> {
        Self::create_key_internal(algo, expiry, |algo, pub_key| KeySpec::Binding {
            algo,
            binding_public_key: pub_key,
        })
    }

    /// Creates a new ephemeral KEM key bound to an existing Binding key.
    pub fn create_bound_kem_key(
        algo: HpkeAlgorithm,
        binding_public_key: PublicKey,
        expiry: Duration,
    ) -> Result<Self, crate::Status> {
        // Validate that the binding key matches the requested KEM algorithm.
        match (&binding_public_key, KemAlgorithm::try_from(algo.kem)) {
            (PublicKey::X25519(_), Ok(KemAlgorithm::DhkemX25519HkdfSha256))
            | (PublicKey::XWing(_), Ok(KemAlgorithm::Mlkem768X25519)) => (),
            _ => return Err(crate::Status::InvalidKey),
        }

        Self::create_key_internal(algo, expiry, move |algo, pub_key| {
            KeySpec::KemWithBindingPub {
                algo,
                kem_public_key: pub_key,
                binding_public_key,
            }
        })
    }

    fn create_key_internal<F>(
        algo: HpkeAlgorithm,
        expiry: Duration,
        spec_builder: F,
    ) -> Result<Self, crate::Status>
    where
        F: FnOnce(HpkeAlgorithm, PublicKey) -> KeySpec,
    {
        let kem = match (
            KemAlgorithm::try_from(algo.kem),
            KdfAlgorithm::try_from(algo.kdf),
            AeadAlgorithm::try_from(algo.aead),
        ) {
            (
                Ok(kem @ (KemAlgorithm::DhkemX25519HkdfSha256 | KemAlgorithm::Mlkem768X25519)),
                Ok(KdfAlgorithm::HkdfSha256),
                Ok(AeadAlgorithm::Aes256Gcm),
            ) => kem,
            _ => return Err(crate::Status::UnsupportedAlgorithm),
        };

        if !is_kem_algorithm_allowed(kem) {
            return Err(crate::Status::UnsupportedAlgorithm);
        }

        let (pub_key, priv_key) = crypto::generate_keypair(kem)?;

        let id = Uuid::new_v4();
        let vault = Vault::new(secret_box::SecretBox::from(priv_key))
            .map_err(|_| crate::Status::CryptoError)?;

        let now = Instant::now();
        let delete_after = now
            .checked_add(expiry)
            .ok_or(crate::Status::UnsupportedAlgorithm)?;

        let record = KeyRecord {
            meta: KeyMetadata {
                id,
                created_at: now,
                delete_after,
                spec: spec_builder(algo, pub_key),
            },
            private_key: vault,
        };

        Ok(record)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proto::{AeadAlgorithm, KdfAlgorithm, KemAlgorithm};

    #[test]
    fn test_create_binding_key_success() {
        let algo = HpkeAlgorithm {
            kem: KemAlgorithm::DhkemX25519HkdfSha256 as i32,
            kdf: KdfAlgorithm::HkdfSha256 as i32,
            aead: AeadAlgorithm::Aes256Gcm as i32,
        };
        let expiry = Duration::from_secs(3600);

        let result = KeyRecord::create_binding_key(algo.clone(), expiry);

        assert!(result.is_ok());
        let record = result.unwrap();

        // Check metadata
        assert!(!record.meta.id.is_nil());
        assert!(record.meta.delete_after > record.meta.created_at);

        // Check spec
        if let KeySpec::Binding {
            algo: a,
            binding_public_key: pk,
        } = record.meta.spec
        {
            assert_eq!(a.kem, algo.kem);
            assert_eq!(pk.as_bytes().len(), 32);
        } else {
            panic!("Unexpected KeySpec variant");
        }
    }

    #[test]
    fn test_create_bound_kem_success() {
        let algo = HpkeAlgorithm {
            kem: KemAlgorithm::DhkemX25519HkdfSha256 as i32,
            kdf: KdfAlgorithm::HkdfSha256 as i32,
            aead: AeadAlgorithm::Aes256Gcm as i32,
        };
        let binding_pubkey =
            PublicKey::from_bytes(KemAlgorithm::DhkemX25519HkdfSha256, [42u8; 32].to_vec())
                .unwrap();
        let expiry = Duration::from_secs(3600);

        let result = KeyRecord::create_bound_kem_key(algo.clone(), binding_pubkey.clone(), expiry);

        assert!(result.is_ok());
        let record = result.unwrap();

        if let KeySpec::KemWithBindingPub {
            algo: a,
            kem_public_key: kpk,
            binding_public_key: bpk,
        } = record.meta.spec
        {
            assert_eq!(a.kem, algo.kem);
            assert_eq!(kpk.as_bytes().len(), 32);
            assert_eq!(bpk, binding_pubkey);
        } else {
            panic!("Unexpected KeySpec variant");
        }
    }

    #[test]
    fn test_get_private_key_uses_record_algorithm() {
        // Both algorithms store 32-byte secrets, so only the spec can tell them apart. Records are
        // built directly because X-Wing keys cannot be created through `KeyRecord` yet.
        for kem in [
            KemAlgorithm::DhkemX25519HkdfSha256,
            KemAlgorithm::Mlkem768X25519,
        ] {
            let algo = HpkeAlgorithm {
                kem: kem as i32,
                kdf: KdfAlgorithm::HkdfSha256 as i32,
                aead: AeadAlgorithm::Aes256Gcm as i32,
            };
            let (public_key, _) = crypto::generate_keypair(kem).unwrap();
            let specs = [
                KeySpec::Binding {
                    algo: algo.clone(),
                    binding_public_key: public_key.clone(),
                },
                KeySpec::KemWithBindingPub {
                    algo,
                    kem_public_key: public_key.clone(),
                    binding_public_key: public_key,
                },
            ];
            for spec in specs {
                let (public_key, private_key) = crypto::generate_keypair(kem).unwrap();
                let now = Instant::now();
                let record = KeyRecord {
                    meta: KeyMetadata {
                        id: Uuid::new_v4(),
                        created_at: now,
                        delete_after: now + Duration::from_secs(60),
                        spec,
                    },
                    private_key: Vault::new(secret_box::SecretBox::from(private_key)).unwrap(),
                };

                let restored = record.get_private_key().expect("get_private_key failed");
                match kem {
                    KemAlgorithm::Mlkem768X25519 => {
                        assert!(matches!(restored, crypto::PrivateKey::XWing(_)))
                    }
                    _ => assert!(matches!(restored, crypto::PrivateKey::X25519(_))),
                }

                // The restored key must actually work with its public key.
                let (sent, enc) = crypto::encap(&public_key).unwrap();
                let received = crypto::decaps(&restored, &enc).unwrap();
                assert_eq!(received.as_slice(), sent.as_slice());
            }
        }
    }

    #[test]
    fn test_add_key() {
        let registry = KeyRegistry::default();
        let algo = HpkeAlgorithm {
            kem: KemAlgorithm::DhkemX25519HkdfSha256 as i32,
            kdf: KdfAlgorithm::HkdfSha256 as i32,
            aead: AeadAlgorithm::Aes256Gcm as i32,
        };

        let record = KeyRecord::create_binding_key(algo, Duration::from_secs(3600))
            .expect("failed to create key");

        let id = record.meta.id;
        registry.add_key(record);

        // Access private field for testing
        let keys = registry.keys.read().unwrap();
        assert!(keys.contains_key(&id));
        assert_eq!(keys.get(&id).unwrap().meta.id, id);
    }

    #[test]
    fn test_remove_key() {
        use memmap2::MmapMut;
        use std::os::unix::io::{AsRawFd, FromRawFd};

        let registry = KeyRegistry::default();
        let algo = HpkeAlgorithm {
            kem: KemAlgorithm::DhkemX25519HkdfSha256 as i32,
            kdf: KdfAlgorithm::HkdfSha256 as i32,
            aead: AeadAlgorithm::Aes256Gcm as i32,
        };

        let record = KeyRecord::create_binding_key(algo, Duration::from_secs(3600))
            .expect("failed to create key");

        let id = record.meta.id;
        registry.add_key(record);

        let removed = registry.remove_key(&id).expect("Key should be present");

        // Prepare spy mapping to check for zeroization after drop
        let fd = removed.private_key.as_raw_fd();
        let len = removed.private_key.get_secret().as_slice().len();

        let spy = unsafe {
            let fd_dup = libc::dup(fd);
            let file = std::fs::File::from_raw_fd(fd_dup);
            MmapMut::map_mut(&file).expect("Failed to map spy")
        };

        // Verify spy sees the data before drop
        assert_eq!(&spy[..len], removed.private_key.get_secret().as_slice());
        assert!(!spy[..len].iter().all(|&b| b == 0));

        drop(removed);

        // Verify zeroization
        assert!(
            spy[..len].iter().all(|&b| b == 0),
            "Key material was not zeroized on drop"
        );

        assert!(registry.remove_key(&id).is_none());
    }

    #[test]
    fn test_get_key_liveness() {
        let registry = KeyRegistry::default();
        let algo = HpkeAlgorithm {
            kem: KemAlgorithm::DhkemX25519HkdfSha256 as i32,
            kdf: KdfAlgorithm::HkdfSha256 as i32,
            aead: AeadAlgorithm::Aes256Gcm as i32,
        };

        // Key that expires in 0 seconds (already expired)
        let record = KeyRecord::create_binding_key(algo, Duration::from_secs(0))
            .expect("failed to create key");

        let id = record.meta.id;
        registry.add_key(record);

        // Should be None because it's expired
        assert!(registry.get_key(&id).is_none());

        // Key that is still alive
        let record2 = KeyRecord::create_binding_key(algo, Duration::from_secs(3600))
            .expect("failed to create key");

        let id2 = record2.meta.id;
        registry.add_key(record2);
        assert!(registry.get_key(&id2).is_some());
    }

    #[test]
    fn test_reaper_functionality() {
        let registry = KeyRegistry::default();
        let algo = HpkeAlgorithm {
            kem: KemAlgorithm::DhkemX25519HkdfSha256 as i32,
            kdf: KdfAlgorithm::HkdfSha256 as i32,
            aead: AeadAlgorithm::Aes256Gcm as i32,
        };

        // Create keys that expire in 2 seconds (reaper test interval is 1s in test)
        let binding_pubkey =
            PublicKey::from_bytes(KemAlgorithm::DhkemX25519HkdfSha256, [42u8; 32].to_vec())
                .unwrap();
        let expiry = Duration::from_secs(4);
        let kem_record =
            KeyRecord::create_bound_kem_key(algo.clone(), binding_pubkey.clone(), expiry)
                .expect("failed to create key");
        let binding_record = KeyRecord::create_binding_key(algo.clone(), expiry)
            .expect("failed to create binding key");

        let kem_id = kem_record.meta.id;
        let binding_id = binding_record.meta.id;
        registry.add_key(kem_record);
        registry.add_key(binding_record);

        // Start reaper
        let stop_signal = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let handle = registry.start_reaper(stop_signal.clone());

        // Wait for < expiry (1s) - keys should still be there
        std::thread::sleep(Duration::from_secs(1));
        assert!(registry.get_key(&kem_id).is_some());
        assert!(registry.get_key(&binding_id).is_some());

        // Wait for > expiry (6s total) - keys should be gone (reaper runs every 1s)
        std::thread::sleep(Duration::from_secs(6));

        // Check raw storage directly to verify reaper removed it,
        // as get_key() also filters by expiry.
        {
            let keys = registry.keys.read().unwrap();
            assert!(
                !keys.contains_key(&kem_id),
                "KEM key should have been removed by reaper"
            );
            assert!(
                !keys.contains_key(&binding_id),
                "Binding key should have been removed by reaper"
            );
        }

        // Clean up
        stop_signal.store(true, std::sync::atomic::Ordering::Relaxed);
        handle.join().unwrap();
    }

    #[test]
    fn test_list_all_keys_filters_expired() {
        let registry = KeyRegistry::default();
        let algo = HpkeAlgorithm {
            kem: KemAlgorithm::DhkemX25519HkdfSha256 as i32,
            kdf: KdfAlgorithm::HkdfSha256 as i32,
            aead: AeadAlgorithm::Aes256Gcm as i32,
        };

        // Key that expires in 0 seconds (already expired)
        let record1 = KeyRecord::create_binding_key(algo.clone(), Duration::from_secs(0))
            .expect("failed to create key");

        // Key that expires in 3600 seconds (not expired)
        let record2 = KeyRecord::create_binding_key(algo.clone(), Duration::from_secs(3600))
            .expect("failed to create key");

        let id2 = record2.meta.id;
        registry.add_key(record1);
        registry.add_key(record2);

        let (keys, total_count) = registry.list_all_keys(0, 10);
        assert_eq!(total_count, 1);
        assert_eq!(keys.len(), 1);
        assert_eq!(keys[0].id, id2);
    }

    fn xwing_algo() -> HpkeAlgorithm {
        HpkeAlgorithm {
            kem: KemAlgorithm::Mlkem768X25519 as i32,
            kdf: KdfAlgorithm::HkdfSha256 as i32,
            aead: AeadAlgorithm::Aes256Gcm as i32,
        }
    }

    #[test]
    fn test_xwing_rejected_when_allowlist_disabled() {
        let _guard = AllowlistTestGuard::with_xwing_enabled(false);
        let algo = xwing_algo();
        let expiry = Duration::from_secs(3600);

        assert!(!is_kem_algorithm_allowed(KemAlgorithm::Mlkem768X25519));
        assert!(is_kem_algorithm_allowed(
            KemAlgorithm::DhkemX25519HkdfSha256
        ));
        assert!(!is_kem_algorithm_allowed(KemAlgorithm::Unspecified));

        assert!(matches!(
            KeyRecord::create_binding_key(algo.clone(), expiry),
            Err(crate::Status::UnsupportedAlgorithm)
        ));

        let xwing_pk =
            PublicKey::from_bytes(KemAlgorithm::Mlkem768X25519, vec![9u8; 1216]).unwrap();
        assert!(matches!(
            KeyRecord::create_bound_kem_key(algo, xwing_pk, expiry),
            Err(crate::Status::UnsupportedAlgorithm)
        ));
    }

    #[test]
    fn test_xwing_binding_and_bound_kem_key_creation() {
        let _guard = AllowlistTestGuard::with_xwing_enabled(true);
        let algo = xwing_algo();
        let expiry = Duration::from_secs(3600);

        let binding_record =
            KeyRecord::create_binding_key(algo.clone(), expiry).expect("X-Wing binding key failed");
        let binding_pk = match &binding_record.meta.spec {
            KeySpec::Binding {
                algo: a,
                binding_public_key,
            } => {
                assert_eq!(a.kem, algo.kem);
                assert_eq!(binding_public_key.as_bytes().len(), 1216);
                binding_public_key.clone()
            }
            _ => panic!("unexpected KeySpec variant"),
        };
        assert!(matches!(
            binding_record.get_private_key().unwrap(),
            crypto::PrivateKey::XWing(_)
        ));

        let kem_record = KeyRecord::create_bound_kem_key(algo.clone(), binding_pk.clone(), expiry)
            .expect("X-Wing bound KEM key failed");
        match &kem_record.meta.spec {
            KeySpec::KemWithBindingPub {
                algo: a,
                kem_public_key,
                binding_public_key,
            } => {
                assert_eq!(a.kem, algo.kem);
                assert_eq!(kem_public_key.as_bytes().len(), 1216);
                assert_eq!(*binding_public_key, binding_pk);
            }
            _ => panic!("unexpected KeySpec variant"),
        }
        assert!(matches!(
            kem_record.get_private_key().unwrap(),
            crypto::PrivateKey::XWing(_)
        ));
    }

    #[test]
    fn test_mixed_kem_and_binding_algorithms_rejected() {
        let _guard = AllowlistTestGuard::with_xwing_enabled(true);
        let expiry = Duration::from_secs(3600);
        let x25519_algo = HpkeAlgorithm {
            kem: KemAlgorithm::DhkemX25519HkdfSha256 as i32,
            kdf: KdfAlgorithm::HkdfSha256 as i32,
            aead: AeadAlgorithm::Aes256Gcm as i32,
        };
        let xwing_algo = xwing_algo();

        let x25519_pk =
            PublicKey::from_bytes(KemAlgorithm::DhkemX25519HkdfSha256, vec![7u8; 32]).unwrap();
        let xwing_pk =
            PublicKey::from_bytes(KemAlgorithm::Mlkem768X25519, vec![9u8; 1216]).unwrap();

        assert!(matches!(
            KeyRecord::create_bound_kem_key(xwing_algo, x25519_pk, expiry),
            Err(crate::Status::InvalidKey)
        ));
        assert!(matches!(
            KeyRecord::create_bound_kem_key(x25519_algo, xwing_pk, expiry),
            Err(crate::Status::InvalidKey)
        ));
    }

    #[test]
    fn test_remove_xwing_key_zeroizes_vault() {
        use memmap2::MmapMut;
        use std::os::unix::io::{AsRawFd, FromRawFd};

        let _guard = AllowlistTestGuard::with_xwing_enabled(true);
        let registry = KeyRegistry::default();
        let record = KeyRecord::create_binding_key(xwing_algo(), Duration::from_secs(3600))
            .expect("failed to create X-Wing key");

        let id = record.meta.id;
        registry.add_key(record);

        let removed = registry.remove_key(&id).expect("Key should be present");
        let fd = removed.private_key.as_raw_fd();
        let len = removed.private_key.get_secret().as_slice().len();
        assert_eq!(len, 32);

        // SAFETY: `fd` is an open memfd_secret owned by `removed`; we duplicate it for the spy mapping.
        let spy = unsafe {
            let fd_dup = libc::dup(fd);
            let file = std::fs::File::from_raw_fd(fd_dup);
            MmapMut::map_mut(&file).expect("Failed to map spy")
        };

        assert_eq!(&spy[..len], removed.private_key.get_secret().as_slice());
        assert!(!spy[..len].iter().all(|&b| b == 0));

        drop(removed);

        assert!(
            spy[..len].iter().all(|&b| b == 0),
            "X-Wing key material was not zeroized on drop"
        );
    }
}
