# Third-party licenses

AutoML Studio is licensed under the GPL-3.0 ([../LICENSE](../LICENSE)). The built web interface
(`automl_studio/static`, shipped in the Python package and the desktop apps) bundles the following code and fonts,
under their own licenses:

| Bundled | Version | License | File |
|---|---|---|---|
| [React](https://github.com/facebook/react) | 19.3.1 | MIT | [react.txt](react.txt) |
| [React DOM](https://github.com/facebook/react) | 19.3.1 | MIT | [react-dom.txt](react-dom.txt) |
| [scheduler](https://github.com/facebook/react) (used by React DOM) | 0.28.0 | MIT | [scheduler.txt](scheduler.txt) |
| [Atkinson Hyperlegible Next](https://github.com/googlefonts/atkinson-hyperlegible-next) (font, via Fontsource) | 5.3.0 | SIL OFL 1.1 | [font-atkinson-hyperlegible-next.txt](font-atkinson-hyperlegible-next.txt) |
| [Bricolage Grotesque](https://github.com/ateliertriay/bricolage) (font, via Fontsource) | 5.3.0 | SIL OFL 1.1 | [font-bricolage-grotesque.txt](font-bricolage-grotesque.txt) |

`tests/test_third_party_licenses.py` fails when a runtime dependency of the web interface
(`automl_studio/web/package.json`) has no license file here.
