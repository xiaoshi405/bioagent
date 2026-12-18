# Security

## Reporting a concern

Please keep vulnerabilities, credentials, private research inputs and identifying details out of public issues and pull requests.

Use **Report a vulnerability** on the [Security tab](https://github.com/xiaoshi405/bioagent/security) if the button is available. Otherwise, open a blank issue titled **Request for private contact** with no technical details or personal information. Wait for the maintainer to arrange a private channel before sharing details.

In private, include the affected commit, platform, impact and a minimal example using non-sensitive inputs. Revoke exposed keys at the provider before sending a report.

## Running BioAgent locally

- Keep the API and web interface on loopback. The demo assumes a trusted local user.
- Keep `.env`, uploaded inputs and logs private. Model-backed requests send data to the configured provider.
- Use an isolated environment without unrelated credentials for code-acting baselines. They can run model-proposed Python. Workflow validation and resource limits do not isolate that code from the host.
