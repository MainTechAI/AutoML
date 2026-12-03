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

The hosted website (`automl_studio/web`, built with `npm run build:hosted`) also bundles two libraries for its visit
statistics. They are not in `automl_studio/static`, so they are not in the Python package or the desktop apps:

| Bundled in the hosted website only | Version | License | File |
|---|---|---|---|
| [@vercel/analytics](https://github.com/vercel/analytics) | 2.0.1 | MIT | [vercel-analytics.txt](vercel-analytics.txt) |
| [@vercel/speed-insights](https://github.com/vercel/speed-insights) | 2.1.0 | Apache-2.0 | [vercel-speed-insights.txt](vercel-speed-insights.txt) |

`tests/test_third_party_licenses.py` fails when a runtime dependency of the web interface
(`automl_studio/web/package.json`) has no license file here.
