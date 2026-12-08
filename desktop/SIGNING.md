# Code signing for AutoML Studio desktop releases

> **Status:** Nothing described here has run with real certificates yet. Every signing step in
> [`.github/workflows/desktop.yml`](../.github/workflows/desktop.yml) is gated on repository secrets and variables
> that do not exist yet; until they are configured, releases build and ship unsigned exactly as before.

## What is signed and how

- **macOS (`AutoML-Studio-macos-arm64.zip`):** When the macOS signing secrets are set, CI imports the *Developer ID
  Application* certificate into a temporary keychain in `$RUNNER_TEMP`, lets PyInstaller sign the executable, bundled
  libraries and `.app` bundle with hardened runtime (`--options=runtime`), timestamps and
  [`desktop/entitlements.plist`](entitlements.plist) (`com.apple.security.cs.allow-unsigned-executable-memory` for
  Python `ctypes`/`libffi` and PyObjC bridges), verifies the signature (`codesign --verify --deep --strict`), and runs
  `--self-test` on the signed app. On `v*` tag builds and `workflow_dispatch`, CI then submits the app to Apple
  notarization (`xcrun notarytool`) and staples the ticket (`xcrun stapler staple`) before creating the release zip.
  An `if: always()` step removes the temporary keychain and key files.
- **Windows (`AutoML-Studio-windows-x64.zip`):** Signed through [SignPath Foundation](https://signpath.org/) (free
  Authenticode signing for open-source projects) on `v*` tag builds and `workflow_dispatch`. After the unsigned build
  passes `--self-test`, CI uploads `dist/AutoML Studio` as a 1-day GitHub Actions artifact, submits it via
  `signpath/github-action-submit-signing-request`, replaces `dist/AutoML Studio` with the signed download, checks that
  `Get-AuthenticodeSignature "dist/AutoML Studio/AutoML Studio.exe"` has status `Valid`, re-runs `--self-test` on the
  signed executable, and then builds the release zip.
- **Linux (`AutoML-Studio-linux-x64.tar.gz`):** Not code-signed. Release archives are accompanied by `SHA256SUMS.txt`.
- **Pull requests (including forks):** Never have access to repository secrets, so all signing and notarization steps
  are skipped and PR builds behave identically to unsigned builds.

## Secrets and variables

### macOS signing (GitHub Actions secrets)

| Name | Type | Description |
| --- | --- | --- |
| `MACOS_CERTIFICATE_P12` | Secret | Base64-encoded `.p12` containing the *Developer ID Application* certificate and private key |
| `MACOS_CERTIFICATE_PASSWORD` | Secret | Password chosen when exporting the `.p12` |
| `MACOS_SIGN_IDENTITY` | Secret | Signing identity common name, e.g. `Developer ID Application: MainTechAI Oy (TEAMID)` |

How to produce them:

1. In an Apple Developer Program account, create a **Developer ID Application** certificate and install it into your
   macOS login keychain (along with the private key that generated its CSR).
2. Find the exact identity string:
   ```bash
   security find-identity -v -p codesigning
   ```
   Copy the quoted `Developer ID Application: ... (TEAMID)` string for `MACOS_SIGN_IDENTITY`.
3. In **Keychain Access**, select the certificate (expand it to confirm the private key is attached), right-click ->
   *Export*, choose **Personal Information Exchange (.p12)**, save as `developer-id.p12`, and pick a strong password
   (`MACOS_CERTIFICATE_PASSWORD`).
4. Base64-encode the `.p12` into a file:
   ```bash
   base64 -i developer-id.p12 | tr -d '\n' > developer-id.p12.b64
   ```

### macOS notarization (GitHub Actions secrets)

| Name | Type | Description |
| --- | --- | --- |
| `APPLE_API_KEY_P8` | Secret | Base64-encoded App Store Connect API private key (`.p8`) |
| `APPLE_API_KEY_ID` | Secret | 10-character Key ID from App Store Connect |
| `APPLE_API_ISSUER_ID` | Secret | Issuer ID (UUID) from App Store Connect |

How to produce them:

1. Open [App Store Connect](https://appstoreconnect.apple.com/) -> **Users and Access** -> **Integrations** ->
   **App Store Connect API** -> **Team Keys**.
2. Generate a new key with the **Developer** role (minimum role needed for `notarytool`).
3. Download the `AuthKey_<KEYID>.p8` file immediately (Apple only allows downloading it once) and note the **Key ID**
   and the **Issuer ID** shown at the top of the page.
4. Base64-encode the `.p8` file:
   ```bash
   base64 -i AuthKey_<KEYID>.p8 | tr -d '\n' > apple-api-key.p8.b64
   ```

### Windows SignPath Foundation (GitHub Actions variables and secret)

| Name | Type | Description |
| --- | --- | --- |
| `SIGNPATH_ORGANIZATION_ID` | Variable | SignPath organization UUID |
| `SIGNPATH_PROJECT_SLUG` | Variable | SignPath project slug (e.g. `automl-studio`) |
| `SIGNPATH_SIGNING_POLICY_SLUG` | Variable | SignPath signing policy slug (e.g. `release-signing`) |
| `SIGNPATH_API_TOKEN` | Secret | API token of the SignPath CI user authorized to submit signing requests |

How to produce them:

1. Apply for free open-source code signing at <https://signpath.org/apply>.
2. Once approved, install the [SignPath GitHub App](https://github.com/apps/signpath) on the repository (required by
   `signpath/github-action-submit-signing-request` v3) and link the repository under SignPath -> **Trusted Build
   Systems**.
3. Copy the three non-secret identifiers from the SignPath web UI:
   - `SIGNPATH_ORGANIZATION_ID`: **Organization** -> **Settings** -> *Organization ID* (also the UUID in the URL).
   - `SIGNPATH_PROJECT_SLUG`: **Projects** -> your project's *Slug*.
   - `SIGNPATH_SIGNING_POLICY_SLUG`: **Projects** -> your project -> **Signing Policies** -> the policy's *Slug*
     (requires an approver or automatic approval policy configured per SignPath Foundation's rules).
4. Create a CI user in SignPath (**Users** -> **Add CI User**), assign it the *Submitter* role on the signing policy,
   and generate an API token for `SIGNPATH_API_TOKEN`.
5. Configure the project's default **Artifact Configuration** XML in SignPath. Because `actions/upload-artifact` with
   `path: dist/AutoML Studio` places the contents of `dist/AutoML Studio` (`AutoML Studio.exe` and `_internal/...`) at
   the root of the uploaded zip, sign `AutoML Studio.exe` inside `<zip-file>`:
   ```xml
   <artifact-configuration xmlns="http://signpath.io/artifact-configuration/v1">
     <zip-file>
       <pe-file path="AutoML Studio.exe">
         <authenticode-sign/>
       </pe-file>
     </zip-file>
   </artifact-configuration>
   ```

## Setting secrets and variables with `gh`

Run from the repository root (or pass `-R MainTechAI/AutoML`). Reading secrets from files keeps key material out of
your shell history; delete the local `.p12`, `.p8`, and `.b64` files afterward.

```bash
# macOS signing
gh secret set MACOS_CERTIFICATE_P12 < developer-id.p12.b64
gh secret set MACOS_CERTIFICATE_PASSWORD < developer-id-password.txt
gh secret set MACOS_SIGN_IDENTITY < macos-identity.txt

# macOS notarization
gh secret set APPLE_API_KEY_P8 < apple-api-key.p8.b64
gh secret set APPLE_API_KEY_ID < apple-key-id.txt
gh secret set APPLE_API_ISSUER_ID < apple-issuer-id.txt

# Windows SignPath
gh variable set SIGNPATH_ORGANIZATION_ID -b "<organization-uuid>"
gh variable set SIGNPATH_PROJECT_SLUG -b "<project-slug>"
gh variable set SIGNPATH_SIGNING_POLICY_SLUG -b "<signing-policy-slug>"
gh secret set SIGNPATH_API_TOKEN < signpath-api-token.txt
```

## Testing before tagging a release

Both macOS notarization and Windows SignPath signing run on `workflow_dispatch`, while the `release` job only runs on
`v*` tags. Before pushing a release tag, trigger a manual run:

```bash
gh workflow run desktop.yml --ref master
```

Watch the run in GitHub Actions, then download the `AutoML-Studio-macos-arm64.zip` and `AutoML-Studio-windows-x64.zip`
artifacts and verify them on real machines:

- **macOS:** unzip and run `spctl -a -vvv -t exec "AutoML Studio.app"` (should report `accepted` / `Notarized
  Developer ID`) and `xcrun stapler validate "AutoML Studio.app"`.
- **Windows:** unzip and run `Get-AuthenticodeSignature "AutoML Studio\AutoML Studio.exe"` in PowerShell (`Status`
  should be `Valid`), then start `AutoML Studio.exe` from a fresh download. The publisher shown is SignPath Foundation. SmartScreen may still warn at first: with this kind of certificate the warning goes away as downloads of the signed app add up, not on the first signed release.

Once signed releases are verified end-to-end, remove the "not code-signed yet" notes from `README.md` and
`desktop/README.md`.
