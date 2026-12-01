# STIS Prediktor - Zlinsky kraj

Static dashboard and data pipeline for table-tennis teams in Zlinsky kraj.

The generated files are [clubs.json](clubs.json), [rosters.json](rosters.json), [matches.json](matches.json),
[details.json](details.json), and [predictions.json](predictions.json). The pipeline is executed by
[GitHub Actions](.github/workflows/pipeline.yml) and can be served by GitHub Pages.

## Current status

The Pages dashboard can be published independently of the data update job, so a failed scrape does not prevent
the app shell from being deployed. If there are no scraped records, the page will say so; it will not invent
match data.

The scraper accepts only HTTP 200 page responses and requires match links before writing JSON. The latest
workflow run reported `Updated: 0 matches`; direct checks of the regional STIS routes currently return HTTP 202.
A successful scrape has not been verified. Check the `update` job in Actions for the exact route/error before
relying on the published data.

Predictions use a roster STR baseline until there is enough match history to train the logistic model. The current
implementation is a transparent baseline, not the Siamese/GBDT ensemble described in the original specification;
do not treat its probabilities as validated forecasts.

After enabling GitHub Pages with **GitHub Actions** as the source, run the workflow manually from **Actions**.
The `publish` job deploys the dashboard even when `update` fails. Once it succeeds, open the Pages URL shown in
the `deploy` job. A blank-data notice means the app is live but the STIS data source still needs resolving.

## Local run

```sh
npm install
npx puppeteer browsers install chrome
npm run scrape
python3 -m pip install -r requirements.txt
python3 train_and_predict.py
npm test
python3 -m unittest discover -s tests -p 'test_*.py'
```
