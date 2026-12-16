# Web Traffic Forecasting

How accurately can I predict the daily traffic to a Wikipedia article two weeks in advance? I collected daily pageviews for 48 articles on the English Wikipedia, including subjects as different as photosynthesis, chess and São Paulo. My first estimate for a Saturday was the median of the four previous Saturdays. I used that forecast as a reference when I fitted Ridge regression and gradient-boosted trees to the history of all 48 articles.

## Reproduce the forecasts

I used Python 3.14.3 on Windows. From the repository root, activate a virtual environment and run the following commands.

```sh
python -m pip install -r requirements.txt
python run.py validation
python run.py test
```

Each command fits the models and writes predictions and metrics to [results](results/). Each of the 12 forecasts covers 14 days for all 48 articles, giving 8,064 predictions per split. I fit the models once per split and update the available pageviews every two weeks. Within each forecast I use only observations available before its first day.

| Split | Last day used for fitting | First forecast | Last forecasted day |
| --- | --- | --- | --- |
| Validation | July 16, 2025 | July 17, 2025 | December 31, 2025 |
| Test | December 31, 2025 | January 1, 2026 | June 17, 2026 |

## Pageviews

The [history](data/history.csv) and [test](data/test.csv) files contain 60,672 daily observations starting January 1, 2023. I used the [Wikimedia Analytics API](https://doc.wikimedia.org/generated-data-platform/aqs/analytics-api/) for English Wikipedia, selecting user traffic across all access methods. Counts refer to pageviews, so two visits by the same reader count twice.

[fetch.py](fetch.py) specifies the articles and date ranges. The snapshots are sufficient to run the experiment offline once the packages are installed. Running `python fetch.py history` or `python fetch.py test` replaces the corresponding snapshot with a fresh response from Wikimedia.
