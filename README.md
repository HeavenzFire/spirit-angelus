# Spirit Angelus

Spirit Angelus is a HeavenzFire project repository for small, auditable tools and experiments.

## Notory study tracker

The repository includes a PowerShell tracker for the six study arts described in the Notory project brief.

- Script: [HeavenzFire-Notory.ps1](./HeavenzFire-Notory.ps1)
- Usage, data format, and accuracy limits: [NOTORY.md](./NOTORY.md)
- Tests: [tests/HeavenzFire-Notory.Tests.ps1](./tests/HeavenzFire-Notory.Tests.ps1)
- CI: [Notory PowerShell validation](./.github/workflows/notory-tests.yml)

The tracker records study-session invocations in append-only JSON Lines format. Its lunar-day calculation is approximate; named time markers are labels, not computed solar hours; and supplied oration excerpts remain incomplete where the source brief used ellipses. Session logs are not proof of retention or learning gain.

## Existing Spirit Angelus prototype

- `spirit-angelus.py` is an experimental NumPy-based numerical loop.
- `OmegaUI.ps1` is a small launcher stub with a machine-specific path and is not a portable installer.

No production deployment, hosted service, or verified cognitive/physical effect is claimed.
