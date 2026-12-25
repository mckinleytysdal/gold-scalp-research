"""Build report/gold_release_report.pdf from the saved results.

Every number in the results sections is read from results/, so the text cannot
drift from the data. Needs Microsoft Edge or Google Chrome to print the PDF.
Usage: python src/charts.py && python src/make_report.py
"""
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", ROOT / "report"
BROWSERS = ["C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
            "C:/Program Files/Google/Chrome/Application/chrome.exe",
            shutil.which("google-chrome") or "", shutil.which("chromium") or ""]

CSS = """
@page { size: Letter; margin: 19mm 20mm 18mm; @bottom-center { content: counter(page); font: 9pt 'Segoe UI', sans-serif; color: #666 } }
body { font: 10.2pt/1.45 Georgia, 'Times New Roman', serif; color: #191919; margin: 0; font-variant-numeric: lining-nums }
h1, h2, th, .meta, figcaption, .verdict { font-family: 'Segoe UI', Arial, sans-serif }
h1 { font-size: 21pt; line-height: 1.2; margin: 0 0 6pt; font-weight: 600 }
.meta { color: #666; font-size: 9.5pt; margin: 0 0 14pt }
h2 { font-size: 13pt; font-weight: 600; margin: 17pt 0 5pt; break-after: avoid }
p, ul, ol { margin: 0 0 8pt } li { margin-bottom: 3pt } ul, ol { padding-left: 17pt }
.verdict { border-top: 2px solid #191919; border-bottom: 1px solid #c2c2c2; padding: 9pt 0; margin: 0 0 12pt; font-size: 10.6pt }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 11pt; font-size: 9.4pt; break-inside: avoid }
th { text-align: right; font-weight: 600; border-bottom: 1px solid #191919; padding: 3pt 6pt; font-size: 8.8pt; vertical-align: bottom }
td { text-align: right; border-bottom: 1px solid #e7e7e7; padding: 3pt 6pt; font-variant-numeric: lining-nums tabular-nums }
th:first-child, td:first-child { text-align: left; padding-left: 0 }
figure { margin: 9pt 0 12pt; break-inside: avoid } img { width: 100%; max-width: 134mm; display: block; margin: 0 auto }
figcaption { font-size: 8.8pt; color: #666; margin-top: 3pt } a { color: #1757ac }
"""


def read(name):
    return json.loads((RES / name).read_text())


def usd(v, digits=2):
    return f"{'+' if v > 0 else '&minus;'}{abs(v):,.{digits}f}"


def num(v, digits=1):
    return f"{'&minus;' if v < 0 else ''}{abs(v):,.{digits}f}"


def table(head, rows):
    h = "".join(f"<th>{c}</th>" for c in head)
    return f"<table><tr>{h}</tr>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>"


def fig(name, caption):
    return f'<figure><img src="{(OUT / "img" / name).as_uri()}" alt=""><figcaption>{caption}</figcaption></figure>'


def build():
    final, dev, sel, perm = (read(f) for f in ("final_tests.json", "dev_summary.json", "selection_check.json",
                                               "permutation_futures_mgc.json"))
    old, new, pool = final["2015-2021"], final["2026"]["primary_costs"], final["pooled_secondary"]
    o, d = old["primary_costs"], dev["primary_costs"]
    row = lambda name, s: [name, s["n"], usd(s["mean"]), num(s["t"]), f"{usd(s['ci95'][0])} to {usd(s['ci95'][1])}",  # noqa: E731
                           f"{s['win_rate']:.0%}"]
    detectable = (1.645 + 0.842) * o["sd"] / math.sqrt(o["n"])
    t26 = pd.read_csv(RES / "final_trades_2026.csv").pnl
    c = pd.read_csv(RES / "census.csv")
    c = c[(c.anchors == "major releases")].set_index(["rule", "costs"])
    names = [("A impulse", "A: follow the first move"), ("B range breakout", "B: break of the first range"),
             ("C momentum burst", "C: follow a burst"), ("AT impulse + trend filter", "AT: first move that agrees with the trend"),
             ("ATL late entry (post-blackout) + trend filter", "ATL: as AT, entered 2 to 10 minutes later")]
    census = []
    for key, label in names:
        r = c.loc[(key, "futures_mgc")]
        census.append([label, f"{r.combos:,}", f"{r['pos_train%']:.1f}%", f"{r['pos_test%']:.1f}%",
                       int(r.wf_oos_n), usd(r["wf_oos_avg$"]), num(r.wf_oos_t)])
    near = sel["neighbours_by_signal_seconds"]
    dsr = sel["deflated_sharpe"]
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Gold after US CPI and jobs reports</title><style>{CSS}</style></head><body>
<h1>Can gold's first move after US CPI and jobs reports be traded?</h1>
<p class="meta">A pre-registered test on tick data, 2015 to 2026 &middot; December 2026 &middot; github.com/mckinleytysdal/gold-scalp-research</p>
<p class="verdict"><b>No.</b> The rule chosen from the search earned {usd(d['mean'])} USD per ounce per trade on the years it was picked from.
On 2015-2021 data that played no part in the search, it lost {abs(o['mean']):.2f} USD per ounce ({o['n']} trades, t = {num(o['t'])}).
The pass line was fixed before the test ran, and the rule missed it by a wide margin.</p>

<h2>1. Question</h2>
<p>Gold often jumps within seconds of the US consumer price index (CPI) and the monthly jobs report (NFP), both released at 08:30 New York time.
Traders commonly claim that the first move continues. This study asks whether a small trader could follow that move and keep a profit after
realistic delay, spread, slippage and commission.</p>
<p>The harder question is how to know. A large enough search always finds something that worked. The project therefore separates finding a rule
from testing it, and the test is the part that counts.</p>

<h2>2. Data</h2>
<ul>
<li><b>Prices:</b> XAUUSD bid and ask ticks with millisecond timestamps from Dukascopy. Data from June 2021 to May 2026 comes from a public
Hugging Face mirror, which matched our own Dukascopy files tick for tick on 293 overlapping hours.</li>
<li><b>Coverage:</b> full trading days from June 2021. For 2015 to mid-2021, only the hours around CPI and NFP releases.</li>
<li><b>Release times:</b> from the BLS, BEA and Federal Reserve, converted from New York time with daylight saving handled.</li>
</ul>
<p>Five Good Friday releases are excluded because the gold market is closed. One release, CPI on 12 August 2020, is excluded because the source
returned no data for its hour. Both exclusions were recorded before any test result was computed.</p>

<h2>3. How a simulated trade is filled</h2>
<p>The backtester walks through ticks one at a time. An order is decided using only quotes already seen. It reaches the market 300 ms later and
fills at the first quote at or after that moment, so a gap in quotes hurts the trade instead of being skipped. Buys pay the ask and sells receive the bid.</p>
<p>The primary cost model imitates micro gold futures: a fixed $0.10 bid-ask spread, $0.20 per ounce of slippage on each side, and $0.20 per ounce of
commission per round trip. That adds up to $0.70 per ounce. Section 6 repeats the test under five other cost models.</p>

<h2>4. The search, 2022-2025</h2>
<p>Five rule families were tested on major US releases, for a total of {sel['parameter_sets']:,} parameter sets. The table shows the share of sets with a
positive average after costs in each half of the data. The walk-forward columns pick the best set on earlier years and then trade the next year.</p>
{table(["Rule family", "Sets compared", "Profitable 2022-23", "Profitable 2024-25", "Walk-forward trades", "Mean USD/oz", "t"], census)}
<p>Most sets lost money in both halves, and no walk-forward result was statistically convincing. The strongest pattern came from family AT, and the
following rule was frozen from it:</p>
<ol>
<li>Three seconds after a CPI or NFP release, measure the move since one second before the release.</li>
<li>Trade in that direction only if it agrees with the price drift over the previous 15 minutes, 60 minutes and the day so far.</li>
<li>Close the trade 60 seconds after entry.</li>
</ol>

<h2>5. The final test, fixed in advance</h2>
<p>The rule, cost model, data and pass line were committed to version control before the test ran (<i>docs/PREREGISTRATION.md</i>):</p>
<ul>
<li><b>2015-2021 decides.</b> Pass requires a mean net profit above zero with one-sided p below 0.05.</li>
<li><b>2026 is descriptive.</b> About five trades were expected, which is too few to decide anything.</li>
<li><b>One run.</b> The program refuses to start with uncommitted code or incomplete data, and refuses to run twice.</li>
</ul>
<p>The coverage check mattered. It found that 89 of the 168 releases in 2015-2021 had missing price files, which the older code would have skipped
without a warning. The gap was filled before the test.</p>

<h2>6. Results</h2>
{table(["Period", "Trades", "Mean USD/oz", "t", "95% interval", "Winners"],
       [row("2022-2025, where the rule was picked", d), row("<b>2015-2021, final test</b>", o), row("2026, descriptive", new), row("2015-2021 and 2026 pooled, secondary", pool)])}
{fig("verdict.png", "Figure 1. Net profit of every trade under the primary cost model. 2026 is left out because its three trades would stretch the axis.")}
<p><b>The rule fails.</b> The one-sided p-value is {o['p_one_sided']:.4f} against a pass line of 0.05. With this sample, the test had about an 80% chance of
detecting a true average profit of ${detectable:.2f} per ounce, well below the {usd(d['mean'])} seen in development. Gold was cheaper in 2015-2021, so equal
percentage moves were worth fewer dollars. Measured in units of pre-release volatility, however, the mean is also negative
({usd(old['atr_units']['mean'])}, t = {num(old['atr_units']['t'])}).</p>
<p>The three trades in 2026 returned {usd(t26[0], 1)}, {usd(t26[1], 1)} and {usd(t26[2], 1)} USD per ounce. They support no conclusion.</p>
{fig("cumulative.png", "Figure 2. Cumulative net profit in each period, primary cost model.")}
<p>Costs do not explain the failure. With every cost removed, the rule still lost {abs(old['by_cost']['zero']['mean']):.2f} USD per ounce in 2015-2021.</p>
{fig("costs.png", "Figure 3. Mean profit under six cost models. Delay is 200 ms to 1 second, and spot models use the quoted spread at 1 to 2 times its size.")}

<h2>7. Why the development result misled</h2>
<p>These checks use 2022-2025 data only. They were run after the final test, to understand it, and had no influence on the verdict.</p>
{fig("search.png", f"Figure 4. All {sel['with_20_trades']:,} parameter sets with at least 20 trades. The chosen rule sits in the far right tail.")}
<p><b>A narrow luck test passed the rule.</b> Shuffling the pre-release trend signs between events, and taking the best of {perm['family_cells']:,} closely
related sets each time, gave a p-value of {perm['p_family_wise']:.3f}. Taken alone, that would have looked like support.</p>
<p><b>A wider one did not.</b> That test ignores the other families that were searched and discarded. The deflated Sharpe ratio estimates the probability that a
result beats the best of N worthless rules, and 0.95 is the usual bar. The real N is unknown because the sets overlap heavily. The rule scores
{dsr['10']:.2f} at N = 10, {dsr['100']:.2f} at N = 100 and {dsr['1000']:.2f} at N = 1,000, so it misses the bar at each.</p>
<p><b>Stable neighbours were not independent evidence.</b> Measuring the first move over 2, 5 or 10 seconds instead of 3 gave t-statistics of
{near['2']['t']:.1f}, {near['5']['t']:.1f} and {near['10']['t']:.1f}. That looks robust, but those variants trade the same 20 releases plus at most one more, so they share the
same luck. At 1 second the sign flipped (t = {num(near['1']['t'])}).</p>

<h2>8. Limits</h2>
<ul>
<li>The result covers this rule and these cost models. It does not prove that no tradable pattern exists after releases.</li>
<li>It cannot separate two explanations: the 2022-2025 result was luck, or it belonged to a high-inflation period that differed from earlier years.
Neither would justify trading the rule.</li>
<li>Prices come from a spot feed. Futures costs are modelled, because no free history of the COMEX order book was available.</li>
<li>Older project notes say each period is "evaluated once" without saying whether that had already happened. No earlier result was found, but a past
look cannot be ruled out.</li>
<li>The search and the final test share one backtester. A second implementation of the rule reproduced every trade, but it uses the same price data.</li>
<li>The code and this report were written with AI assistance (Claude).</li>
</ul>

<h2>9. Conclusion</h2>
<p>A rule with t = {d['t']:.1f}, stable neighbours and a passing permutation test still failed on new data. The useful product of this project is the
process that caught it: a fixed question, a sealed test and a published negative result. The rule should not be traded, and reversing it would only be a
new rule chosen after seeing the answer.</p>

<h2>References</h2>
<ul>
<li>Bailey, D. H. and L&oacute;pez de Prado, M. (2014). The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality.
<i>Journal of Portfolio Management</i>, 40(5).</li>
<li>White, H. (2000). A Reality Check for Data Snooping. <i>Econometrica</i>, 68(5).</li>
</ul>
<p class="meta">Research only. Not trading advice.</p>
</body></html>"""


def main():
    browser = next((b for b in BROWSERS if b and Path(b).exists()), None)
    if not browser:
        raise SystemExit("Microsoft Edge or Google Chrome is needed to print the PDF.")
    pdf = OUT / "gold_release_report.pdf"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        page = Path(tmp) / "report.html"
        page.write_text(build(), encoding="utf-8")
        subprocess.run([browser, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={tmp}/profile",
                        f"--print-to-pdf={pdf}", page.as_uri()], check=True, capture_output=True, timeout=60)
    print("wrote", pdf, f"{pdf.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
