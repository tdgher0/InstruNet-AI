# Security policy

## Supported use

InstruNet AI is a local portfolio application. Start Streamlit on
`127.0.0.1` using the README command. The app has no account system or
multi-user access controls. Public hosting requires a separate deployment
review covering authentication, request limits, resource limits, and logging.

## Report a vulnerability

After the repository is published, use **Security → Report a vulnerability**
if private reporting is enabled. Otherwise, contact the maintainer privately
through their GitHub profile. Include the affected version or commit, your
platform, the observed impact, and enough detail to reproduce the issue
with a non-sensitive sample. Keep credentials and private audio out of
reports. Share sensitive details privately with the maintainer.

## Handling uploads and checkpoints

- The web app accepts WAV or MP3 up to 50 MB and 10 minutes. The decoder
  checks that the encoded format matches the extension and rejects
  unsupported sample rates, channel counts, and non-finite input.
- Uploaded audio is analyzed from a temporary file with an app-generated
  name. The temporary directory is removed after processing. App results
  are kept in the current session, and downloaded reports include the
  original base filename.
- Load checkpoints from a trusted source and verify the SHA-256 of the demo
  checkpoint as shown in the README. The loader uses PyTorch's
  `weights_only=True` mode. The upload interface accepts audio only.
- Keep private audio, datasets, local environments, credentials, generated
  user reports, and experimental weights out of the repository.
