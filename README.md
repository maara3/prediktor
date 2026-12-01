# STIS Prediktor - Zlinsky kraj

Serverless extraction and match prediction pipeline for the Zlin regional table-tennis associations.

The generated files are [clubs.json](clubs.json), [rosters.json](rosters.json), [matches.json](matches.json),
[details.json](details.json), and [predictions.json](predictions.json). The pipeline is executed by
[GitHub Actions](.github/workflows/pipeline.yml) and can be served by GitHub Pages.

## Local run

```sh
npm install
npx puppeteer browsers install chrome
npm run scrape
python3 -m pip install -r requirements.txt
python3 train_and_predict.py
npm test
```
