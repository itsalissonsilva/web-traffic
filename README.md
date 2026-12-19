# Web Traffic Forecasting

How accurately can I predict the daily traffic to a Wikipedia article two weeks in advance? I collected daily pageviews for 48 articles on the English Wikipedia, including subjects as different as photosynthesis, chess and São Paulo. My first estimate for a Saturday was the median of the four previous Saturdays. I used that forecast as a reference when I fitted Ridge regression and gradient-boosted trees to the history of all 48 articles.

![Actual and predicted daily pageviews over four consecutive forecasts](figures/wiki-traffic.png)

The figure shows the sum of daily visits to the articles on photosynthesis, mitosis, cellular respiration and DNA from January 29 through March 25, 2026. In scoring the models I kept the counts for each article separate.

## Test results

TimesFM 2.5 gave the smallest errors, followed very closely by Chronos-2. I was less convinced by the improvement I got from combining the regression and tree forecasts. The three rules I retained reduced the mean absolute error by about a visit and a half per prediction compared with the trees with annual lags.

| Forecast | sMAPE | MAE in views | RMSE in views |
| --- | ---: | ---: | ---: |
| Last day | 15.244% | 660.30 | 1,615.33 |
| Last week | 13.329% | 622.04 | 1,772.70 |
| Four-week weekday median | 12.981% | 582.79 | 1,540.70 |
| Ridge | 11.476% | 510.53 | 1,454.65 |
| Gradient boosting | 11.411% | 512.41 | 1,473.94 |
| Gradient boosting with annual lags | 11.043% | 502.47 | 1,473.80 |
| Chronos-2 | 10.381% | 482.15 | 1,446.18 |
| TimesFM 2.5 | 10.241% | 473.85 | 1,438.56 |
| AI-assisted autoresearch | 11.029% | 500.98 | 1,468.92 |

I used symmetric mean absolute percentage error (sMAPE) to give a percentage error on a quiet article the same weight as one on a popular article. I divide twice the absolute error by the sum of the observed and predicted counts, take a value of zero when both are zero, then average across the 8,064 predictions and express the result as a percentage.

![Test sMAPE by fortnight across the twelve forecast windows](figures/wiki-test.png)

### How far ahead can I forecast?

When I used Wednesday's traffic as my estimate for the following days, the sMAPE went from 7.29% on Thursday to 22.30% on Saturday. Since all twelve forecasts began on a Thursday, I couldn't tell from this comparison how much of the increase I could attribute to forecasting two days further ahead and how much to the change in traffic over the weekend.

I therefore compared the two Thursdays in each forecast. With TimesFM the error rose from 6.77% on the first Thursday to 10.42% on the second, whereas for the two Saturdays the corresponding figures were 10.65% and 11.10%. The extra week made a much smaller difference on Saturdays in this sample.

| Forecast | Day 1 (Thu) | Day 8 (Thu) | Days 1 to 7 | Days 8 to 14 |
| --- | ---: | ---: | ---: | ---: |
| Last day | 7.29% | 13.27% | 14.07% | 16.42% |
| Four-week weekday median | 12.53% | 13.70% | 12.76% | 13.20% |
| Gradient boosting with annual lags | 7.45% | 11.30% | 10.39% | 11.69% |
| Chronos-2 | 6.80% | 10.68% | 9.64% | 11.12% |
| TimesFM 2.5 | 6.77% | 10.42% | 9.60% | 10.88% |
| AI-assisted autoresearch | 7.34% | 11.21% | 10.38% | 11.68% |

For each day ahead I averaged the percentage errors over 576 predictions, one for each of the 48 articles at each of the twelve forecast dates. I used the [saved forecasts](results/) to calculate [sMAPE, MAE and RMSE for all fourteen days](results/horizons.csv). Run `python horizons.py` to see the results for all nine models or `python horizons.py --save` to regenerate the CSV.

### The five largest errors for TimesFM

The largest error I got with TimesFM was for the article on Argentina on June 17, 2026, the last day of a two-week forecast. I had predicted 6,184 views, compared with 45,813 recorded that day. The median of the four Wednesdays available when I made the forecast was 5,911 views, so even though TimesFM came closer, the two estimates were only 273 views apart.

I sorted the 8,064 test predictions by absolute error in pageviews and compared each one with the weekday median for the same article and date. [misses.py](misses.py) reads the saved predictions locally. The first command prints the five largest errors for TimesFM and the second repeats the comparison for the forecast I obtained with autoresearch.

```sh
python misses.py
python misses.py --model Autoresearch --top 10
```

| Article | Date | Observed | TimesFM 2.5 | Weekday median |
| --- | --- | ---: | ---: | ---: |
| Argentina | June 17 | 45,813 | 6,184 | 5,911 |
| Artificial intelligence | March 24 | 47,069 | 11,815 | 12,960 |
| Moon | March 3 | 35,690 | 6,397 | 6,104 |
| Moon | April 6 | 33,336 | 5,409 | 5,398 |
| Moon | April 7 | 28,587 | 5,482 | 5,512 |

I rounded the estimates in the table to the nearest view. Three of the five errors were for the article on the Moon, two of them on consecutive days within the same forecast. Since I chose these dates by looking for the largest errors made by TimesFM, I would use the full test set to compare the two methods. Over those five observations the MAE was 31,041.71 for TimesFM and 30,922.00 for the weekday median, whereas over all the test dates it was 473.85 and 582.79, respectively.

## Check the results locally

I used Python 3.14.3 on Windows. From the repository root, activate a virtual environment and run the following commands. The saved [predictions and reports](results/) are sufficient for these checks. They require no API keys or model downloads.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python review.py
python plots.py
```

The tests check the weekday forecasts, the treatment of zero counts, the separation of past and future observations and the reported scores. [review.py](review.py) checks the decisions against the saved validation errors and measures how much each accepted change contributed on the test dates. [plots.py](plots.py) writes eleven PNGs to `figures/`.

## Fit the models and replay the trials

The following commands replace the corresponding files in `results/`. Run them in order in a clean checkout if you want to compare your results with mine.

```sh
python run.py validation
python autoresearch.py study
python run.py test
python autoresearch.py confirm
python review.py
```

Each split comprises twelve two-week forecasts for each of the 48 articles. I fit the models once per split and update the available pageviews every two weeks. Within each forecast I use only observations available before its first day.

| Split | Last day used for fitting | First forecast | Last forecasted day |
| --- | --- | --- | --- |
| Validation | July 16, 2025 | July 17, 2025 | December 31, 2025 |
| Test | December 31, 2025 | January 1, 2026 | June 17, 2026 |

### AI-assisted autoresearch

![Forecast errors inform a rule change which is retained only if validation sMAPE falls](figures/wiki-autoresearch-loop.svg)

I gave a coding agent the validation errors and let it propose changes to the way I combined the predictions of Ridge and two gradient boosting models. [proposals.json](proposals.json) contains the six proposals in the order in which I tested them. The script replays those decisions locally, so the results can be reproduced without calling an agent. It keeps a change only if it lowers the mean sMAPE over all twelve validation periods.

![Validation score and decision for each of the six trials](figures/wiki-trials.png)

For instance, rescaling the counts from the same weekdays a year earlier reduced the error in the last two weeks of December, but made the forecast worse in ten of the twelve periods. I discarded that change. The [trial log](results/research-log.json) records the decisions and the [test report](results/confirmation.json) includes the SHA-256 digest of that log. All the dates shown here have already been evaluated, so I would reserve new dates to test further revisions.

### Repeat the pretrained model comparison

I used [Chronos-2](https://huggingface.co/amazon/chronos-2) and [TimesFM 2.5](https://huggingface.co/google/timesfm-2.5-200m-pytorch) as independent comparisons. For each forecast I supplied the preceding 512 daily counts for the article and used the median of the predictive distribution as my estimate. The interval runs from the 10th to the 90th percentile. Both checkpoints were released during the validation period, so I would use the 2026 results for comparisons across all the models.

To repeat inference on CPU, allow about 1.4 GB for the two sets of weights. The downloader pins the model revisions and verifies the SHA-256 digest of each weights file.

```sh
python -m pip install -r requirements-foundation.txt
python checkpoints.py .cache/models
python foundation.py .cache/models
python plots.py
```

## Pageviews

The [history](data/history.csv) and [test](data/test.csv) files contain 60,672 daily observations starting January 1, 2023. I used the [Wikimedia Analytics API](https://doc.wikimedia.org/generated-data-platform/aqs/analytics-api/) for English Wikipedia, selecting user traffic across all access methods. Counts refer to pageviews, so two visits by the same reader count twice.

[fetch.py](fetch.py) specifies the articles and date ranges. The snapshots are sufficient to run the experiment offline once the packages are installed. Running `python fetch.py history` or `python fetch.py test` replaces the corresponding snapshot with a fresh response from Wikimedia.
