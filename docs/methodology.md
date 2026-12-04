# Research methodology

## Implemented return series

For adjacent exchange sessions, let $C_t$ be the regular close in USD per share on the session's own share basis, $D_t$ the ex-date cash distribution per share on that same basis, and $S_t$ the number of new shares per previous share following any split. The gross one-session total return factor and log return are

$$
G_t = \frac{S_t(C_t + D_t)}{C_{t-1}},
\qquad r_t = \log G_t.
$$

A positive $r_t$ is a gain. Returns are dimensionless decimals. The formula treats the cash amount as available for reinvestment at the ex-date close and ignores taxes, fees, and payment timing. It assumes every price and action was normalized consistently. A two-for-one split with prices of USD 102 and USD 51 and no cash distribution gives $G_t=1$. A subsequent ex-date close of USD 50 with USD 1 cash gives $G_{t+1}=1$. These examples use fictional inputs from the fixture.

The NYSE calendar provides session labels and scheduled closes for this fixed U.S. universe. The study assumes the selected Nasdaq listings share those regular sessions and close times. Verify exceptional schedule differences and listing-specific halts when qualifying the actual data. A missing current or prior bar makes the return null. Gaps in the session grid must remain visible in downstream model inputs and target windows. Weekends and holidays do not break adjacency between exchange sessions.

## Forecast timeline and realized target

The forecast origin is after the close data for session $t$ becomes available. The stored scheduled close is a calendar timestamp. A snapshot's observed retrieval time does not establish historical publication or first availability. Restated bars or actions can persist in current downloads. Without historical vintages, forecasts reconstructed from those files will be labeled retrospective.

For horizons $h \in \{1,5,21\}$ exchange sessions, the realized annualized variance proxy is $v_{t,h}=(252/h)\sum_{j=1}^h r_{t+j}^2$. Volatility is $100\sqrt{v_{t,h}}$ in annualized percentage units. Any missing return invalidates its containing target window. Close-to-close returns include overnight moves and provide a noisy proxy for latent volatility.

The study uses 2010–2014 for initial history, 2015–2017 for development, and 2018–2025 for the chronological holdout. Development targets must finish before the holdout begins. Holdout models keep learning from returns observed at or before each origin under the fixed protocol. Configuration changes prompted by holdout inspection must be disclosed.

## Forecast models

The model API returns a tuple of conditional daily variances, one for each of the next $h$ sessions, in decimal log-return units squared. All models use a zero conditional mean. If $f_{t,j}$ denotes the forecast for session $t+j$, the saved annualized variance is $\hat v_{t,h}=(252/h)\sum_{j=1}^h f_{t,j}$ and the saved volatility is $100\sqrt{\hat v_{t,h}}$ as an annualized percentage.

- **Rolling historical variance** uses the trailing 21-session mean square of returns, including the origin. The forecast is flat across the horizon.
- **EWMA** initializes from the mean squared return of the first 21 contiguous returns and updates via $q_{t+1}=0.94q_t+0.06r_t^2$. The conditional expected variance is flat across the horizon under the EWMA recursion.
- **GARCH(1,1)** fits a zero-mean Gaussian likelihood on the most recent 1,260 contiguous returns. The optimizer sees percentage returns for conditioning. Fitted $\omega$ and variance are divided by $100^2$ for the rest of the pipeline. At the origin, $q_{t+1}=\omega+\alpha r_t^2+\beta q_t$. For later steps, $f_{t,j+1}=\omega+(\alpha+\beta)f_{t,j}$. The fit must converge and meet $\omega>0$, $\alpha,\beta\ge0$, and $\alpha+\beta<1$. The unconditional variance under these assumptions is $\omega/(1-\alpha-\beta)$. Near-unit persistence can make that estimate unstable. A Gaussian likelihood does not establish Gaussian return tails.

GARCH refits on the first available exchange session of each ISO week in the forecast range. The first configured origin may fall midweek. On other sessions the runner updates the conditional variance using the new return and keeps parameters fixed. A failed fit clears GARCH forecasts through the next scheduled attempt. Missing returns reset the recursive states and trailing windows. GARCH waits for a full contiguous window and a scheduled refit. This strict policy can reduce coverage after gaps. Failed and unavailable forecasts carry a status and null values.

Models expose fit, forecast, serialize, and diagnostics methods. The versioned JSON state can be restored with restore_model from volatility_forecasting.models. The fitted state records parameters and the next conditional variance. GARCH diagnostics include the optimizer outcome, persistence, and lag-one autocorrelations of standardized residuals and their squares. The residual statistics describe the fit window and are screening diagnostics.

## Forecast run files

| File | Contents |
|---|---|
| forecasts.parquet | One row per symbol, origin, model, and horizon. Includes period, scheduled UTC origin close, fit-through date, contiguous history length, forecast variance and volatility, and availability status. Fit-through is the rolling estimate date, EWMA seed date, or GARCH parameter-fit date. Daily state updates can extend through the origin. |
| targets.parquet | One row per symbol, origin, and horizon. Includes period, target-end session if present, realized variance and volatility, and availability status. Windows with a missing return, across a period boundary, or extending beyond the snapshot remain visible. |
| garch_refits.json | One row per attempted fit, including failed attempts and their reasons. |
| model_states.json | The last successful state per symbol and model with its as-of date. Its date can precede the last origin. Resume only after checking data continuity. |
| forecast.toml and manifest.json | Exact settings, outcome counts, software versions, source snapshot hashes, and hashes of the run artifacts. |

The forecast and target tables join on symbol, origin, horizon, and period. Forecast generation uses only the return prefix through each origin. Labels are computed separately and can include sessions after the origin only within the same study period. The synthetic check validates this timeline and the model arithmetic. Optimizer outcomes can vary across platforms.

## Evaluation and reproducibility

The evaluator checks the run and snapshot manifests, the return grid, and the units, horizons, origins, and period membership of the saved forecasts and targets. It recomputes the realized target from the linked snapshot to catch inconsistent labels. The report persists input hashes and exact analysis settings.

### Loss and coverage

The primary score is mean QLIKE, $\log(\tilde v) + v/\tilde v$ with $\tilde v=\max(\hat v, 10^{-8})$, where both variance values are annualized decimal units. The floor applies only to predicted variance for QLIKE. The realized value can be zero. Lower loss is better and the loss can be negative. MAE and RMSE use $100(\sqrt{\hat v}-\sqrt v)$ errors in annualized percentage points, with original forecasts. Report the floor-hit count along with the score.

Each asset, horizon, period, and subgroup uses common origins with a valid realized target and a valid forecast from **all three models**. Per-model availability is reported on all origins and on eligible targets. Common-sample scores can underrepresent dates when a model fails. Report coverage alongside accuracy. Empty comparisons carry null scores.

Paired differences subtract the rolling model's QLIKE from the challenger loss. Approximate 95% intervals use Bartlett-weighted autocovariances of centered paired differences with lag $\max(5,h-1)$ under the research config. Products are formed only when both paired differences exist at the required exchange-session distance. Gaps and subgroup exclusions remain on the original session grid. The variance of the mean uses the squared count of valid paired observations in the denominator. Intervals require at least the configured minimum count and twice the number of included lags counting lag zero. They are pointwise and exploratory. Longer dependence, parameter estimation, section selection, and multiple comparisons limit inferential claims.

### Regimes, stress, and calibration

Compute SPY's annualized trailing 21-session volatility from returns through each origin. Estimate its 75th percentile from available development observations only. Apply that fixed cutoff to the holdout. A value strictly above the cutoff is high volatility. Missing benchmark history yields an unknown regime. Development regime scores are descriptive because the threshold uses the full development window. The provided synthetic configuration uses its fictional benchmark.

Stress samples group origins by the prespecified 2020 initial COVID-19 drawdown and calendar-year 2022 windows in the study config. Target windows can extend beyond an event within the same evaluation period. Events and volatility regimes can overlap. Treat their scores as conditional descriptive results.

Calibration bins group forecasts by quantiles within each full asset, horizon, period, and model sample, keeping tied forecasts together and dropping empty bins. Compare mean predicted and mean realized variance per bin and report counts. The overall ratio compares mean realized to mean predicted variance. Spearman correlation describes whether larger forecast variances tend to coincide with larger realized variances within the same asset over time. The calibration bins and rankings are descriptive. Rolling QLIKE uses a 60-session window in the research config and requires matched losses on at least 80% of those sessions.

The report summarizes accepted GARCH fits' persistence and residual dependence and exports the full fit log, including failures. Persistence below one is a model constraint rather than evidence that the data-generating process is stationary. Report dated price gaps and large-return flags alongside the diagnostics. The present-day universe and the retrospective holdout limit broader claims. Forecast accuracy alone cannot establish economic value or VaR validity.

### Report files

Inspect the HTML offline and use its linked CSVs for exact values. The scores export includes development and holdout results, origin and target counts, subgroup labels, and model coverage. Calibration and rolling-loss exports cover both periods. The GARCH exports give attempted refits with failure reasons and summaries by asset and period. The data-quality export gives dates for missing sessions, suppressed returns after missing bars, and large-return flags. Every CSV includes the data kind. Report artifacts are tied to the run and source snapshot by the report manifest.
