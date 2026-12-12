# Security policy

Report suspected vulnerabilities privately to the maintainers through GitHub's private reporting mechanism when available. Include affected versions and reproduction details without attaching real patient data, secrets, or proprietary material.

The application never loads legacy FAISS pickle artifacts. It parses a bounded JSON format and constructs a new in-memory flat index from validated vectors. Rebuild earlier indexes from their original trusted documents. The experiment CLI uses a run-local index. The interactive index is local shared state within one installation.

Upload names are sanitized and contained. Use only rights-cleared PDFs and text, and follow upload and corpus limits. Run artifacts contain model outputs and may quote inputs. Keep them private until reviewed. Reference and passage retention requires explicit CLI opt-in. Logging defaults to console and retrieval logs omit question text.

Retrieved documents and model output are untrusted. They are not given access to tools or shell commands. Prompts cannot guarantee immunity to instruction-following attacks embedded in a source. The app is intended for trusted local users. Restrict file and dashboard access and keep dependencies current.

The December 2026 review added article-level license checks, canonical PMC identifiers, embedding revision checks and rejection of persisted-index symlinks. Licensing classification is limited to accepted Creative Commons URLs. The dated dependency advisory scope and outstanding Docker check are recorded in the [validation report](docs/FINAL_VALIDATION_REPORT.md).
