from __future__ import annotations

import pathlib
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = pathlib.Path(__file__).resolve().parent.parent
REPORT = ROOT / 'report'
DATA = ROOT / 'results' / 'data'
TABLES = ROOT / 'results' / 'tables'
FIGS = ROOT / 'results' / 'figures'

metrics = pd.read_csv(TABLES / 'performance_metrics.csv')
returns = pd.read_csv(DATA / 'fund_returns.csv')
weights = pd.read_csv(DATA / 'fund_weights.csv')
sentiment = pd.read_csv(DATA / 'sector_sentiment_index.csv')
coverage = pd.read_csv(TABLES / 'sector_sentiment_coverage_reliability.csv')
terms = pd.read_csv(TABLES / 'sentiment_term_frequency.csv')
fusion = pd.read_csv(TABLES / 'sentiment_fusion_comparison.csv')
asset_class = pd.read_csv(TABLES / 'asset_class_weights_over_time.csv')

# Key rows
best = metrics.sort_values('sharpe', ascending=False).iloc[0]
base = metrics[metrics['fund'] == 'Combined NewsLens Risk Parity'].iloc[0]
overlay = metrics[metrics['fund'] == 'Combined NewsLens Breadth-Sentiment'].iloc[0]
eq = metrics[metrics['fund'] == 'Combined Equal Weight'].iloc[0]
minv = metrics[metrics['fund'] == 'Combined Minimum Variance'].iloc[0]
maxs = metrics[metrics['fund'] == 'Combined Maximum Sharpe'].iloc[0]

def pct(x):
    return f"{x:.2%}"

def num(x):
    return f"{x:.2f}"

latest = asset_class.sort_values('rebalance_date').groupby(['fund','asset_class']).tail(1)
last_wide = latest.pivot(index='fund', columns='asset_class', values='weight').fillna(0)

REPORT.mkdir(exist_ok=True)
doc = Document()
sec = doc.sections[0]
sec.top_margin = Inches(0.55)
sec.bottom_margin = Inches(0.55)
sec.left_margin = Inches(0.65)
sec.right_margin = Inches(0.65)

styles = doc.styles
styles['Normal'].font.name = 'Arial'
styles['Normal']._element.rPr.rFonts.set(qn('w:eastAsia'), 'Arial')
styles['Normal'].font.size = Pt(9.4)
for name in ['Heading 1','Heading 2','Heading 3']:
    styles[name].font.name = 'Arial'
    styles[name]._element.rPr.rFonts.set(qn('w:eastAsia'), 'Arial')
styles['Heading 1'].font.size = Pt(15)
styles['Heading 2'].font.size = Pt(12)
styles['Heading 3'].font.size = Pt(10.5)

# header/footer
header = sec.header.paragraphs[0]
header.text = 'NewsLens Funds - FINS3645 Project B - z5581577'
header.alignment = WD_ALIGN_PARAGRAPH.CENTER
for run in header.runs:
    run.font.size = Pt(8)
    run.font.color.rgb = RGBColor(80,80,80)
footer = sec.footer.paragraphs[0]
footer.text = 'NewsLens Funds - FINS3645 Project B - z5581577'
footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
for run in footer.runs:
    run.font.size = Pt(8)
    run.font.color.rgb = RGBColor(90,90,90)

# helpers
def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:fill'), fill)
    tcPr.append(shd)

def set_cell_text(cell, text, bold=False, color=None):
    cell.text = ''
    p = cell.paragraphs[0]
    r = p.add_run(str(text))
    r.bold = bold
    r.font.name = 'Arial'
    r._element.rPr.rFonts.set(qn('w:eastAsia'), 'Arial')
    r.font.size = Pt(8)
    if color:
        r.font.color.rgb = RGBColor(*color)

def add_par(text, style=None, bold=False, italic=False):
    p = doc.add_paragraph(style=style)
    r = p.add_run(text)
    r.bold = bold
    r.italic = italic
    return p

def add_table(df, cols, formats=None, max_rows=None):
    formats = formats or {}
    show = df[cols].copy()
    if max_rows:
        show = show.head(max_rows)
    table = doc.add_table(rows=1, cols=len(cols))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = 'Table Grid'
    hdr = table.rows[0].cells
    for i, c in enumerate(cols):
        set_cell_text(hdr[i], c.replace('_',' ').title(), True, (255,255,255))
        shade(hdr[i], '1F4E79')
    for _, row in show.iterrows():
        cells = table.add_row().cells
        for i, c in enumerate(cols):
            val = row[c]
            if c in formats:
                val = formats[c](val)
            set_cell_text(cells[i], val)
            cells[i].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    return table

def add_fig(path, caption, width=6.3):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run()
    r.add_picture(str(path), width=Inches(width))
    cap = doc.add_paragraph(caption)
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.runs[0].italic = True
    cap.runs[0].font.size = Pt(8.5)
    cap.runs[0].font.color.rgb = RGBColor(47, 84, 150)

# Title
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run('NewsLens Funds')
r.bold = True
r.font.size = Pt(22)
r.font.color.rgb = RGBColor(31, 78, 121)
add_par('Project B: Funds, Sentiment and App', bold=True).alignment = WD_ALIGN_PARAGRAPH.CENTER
add_par('Student: z5581577 | Course: FINS3645 Financial Market Data Design & Analysis | Data Factory Floor Stations 3-4').alignment = WD_ALIGN_PARAGRAPH.CENTER
add_par(f"Best out-of-sample fund: {best['fund']} | Sharpe {num(best['sharpe'])} | Return {pct(best['annualised_return'])} | Max drawdown {pct(best['max_drawdown'])}", bold=True).alignment = WD_ALIGN_PARAGRAPH.CENTER

add_par('Product proposition: NewsLens Funds is a headline-aware investor app that compares long-only equity-plus-crypto funds and tests whether a lagged news signal should be trusted only when coverage is strong enough. The build converts the Part A NewsLens foundation into precomputed model artifacts, a Streamlit product, and an evidence-led written report.')

add_par('Executive summary', 'Heading 1')
add_par(f"NewsLens Funds turns the z5581577 Part A data foundation into a working FinTech product. The app targets financially literate retail investors who want a fund comparison tool that does not hide headline coverage assumptions. Every fund is evaluated out of sample, every method has a fact-sheet view, and the sentiment signal is treated as a lagged and breadth-conditioned input rather than a hindsight narrative.")
add_par(f"The strongest risk-adjusted result in the submitted backtest is {best['fund']}, with annualised return of {pct(best['annualised_return'])}, annualised volatility of {pct(best['annualised_volatility'])}, Sharpe ratio of {num(best['sharpe'])}, and maximum drawdown of {pct(best['max_drawdown'])}. Equal Weight achieved the highest raw return at {pct(eq['annualised_return'])}, but it also carried a much deeper drawdown of {pct(eq['max_drawdown'])}. Maximum Sharpe was fragile, with a Sharpe ratio of {num(maxs['sharpe'])}, which is consistent with the risk of relying on noisy sample mean estimates in a short panel that includes crypto.")
add_par(f"The innovation layer is a headline-breadth-adjusted sentiment overlay. Headlines are scored using a compact finance-aware lexicon, converted into a 0-100 sector Fear & Greed style index, standardised within sector, lagged by one trading day, and then weighted by headline coverage before it affects equity weights. This makes the extension consistent with the NewsLens theme: sentiment is not accepted as useful simply because it exists. The overlay delivered a Sharpe of {num(overlay['sharpe'])} versus {num(base['sharpe'])} for the base NewsLens Risk Parity fund, while improving maximum drawdown from {pct(base['max_drawdown'])} to {pct(overlay['max_drawdown'])}. The result is mixed but useful because it shows a potential risk-control role without overclaiming return enhancement.")
add_par('The deployed app is deliberately lightweight. It does not run optimisation or score text on Streamlit Community Cloud. It reads precomputed CSVs and figures from results/, allowing a user to compare funds, open fund fact sheets, inspect sentiment reliability, and test allocations across finished funds.')

add_par('1. Funds and backtest design', 'Heading 1')
add_par('Part B extends the Data Factory Floor from clean data and features into model design and implementation. The structured input is the Part A combined return panel, containing 50 equity tickers and 10 crypto assets on the equity trading calendar. The unstructured input is the deduplicated and trading-date-aligned headline panel. Raw parquet files are not committed; this folder uses derived Part A artifacts and precomputed Part B outputs.')
add_par('The fund universe is investor-facing. Each fund name describes something a user can select in the app. The combined equity-plus-crypto family is implemented with four baseline methods: Equal Weight, Minimum Variance, Maximum Sharpe and NewsLens Risk Parity. The extension adds NewsLens Breadth-Sentiment, which starts from Risk Parity and applies a headline-breadth-adjusted sector sentiment overlay. All funds are long-only and use a 12% single-asset cap to reduce corner solutions and make the comparison more credible for a retail-facing product.')
add_par(f"The backtest is walk-forward and out of sample. The first 252 trading days form the initial estimation window. On each monthly rebalance date, the model estimates inputs from data strictly before that date, chooses weights, and then holds those weights over the following observed month. The first live backtest date is {metrics['first_live_date'].iloc[0][:10]} and the risk-free rate is set to zero for Sharpe ratios. This design prevents the in-sample error of judging a portfolio on the same data used to choose its weights.")
add_par('The four baseline methods intentionally represent different modelling risks. Equal Weight is a transparent benchmark and does not estimate expected returns or covariances. Minimum Variance focuses on covariance control. Maximum Sharpe is more ambitious because it uses sample means and covariances, but that also makes it fragile. Risk Parity uses inverse volatility, spreading risk more evenly without relying on return forecasts. The NewsLens extension asks whether a text signal should be allowed to tilt only the equity sleeve when the news coverage itself looks reliable enough.')

add_par('Table 1. Out-of-sample performance metrics across submitted funds.', italic=True)
add_table(metrics, ['fund','annualised_return','annualised_volatility','sharpe','max_drawdown','n_days'], {
    'annualised_return': pct, 'annualised_volatility': pct, 'sharpe': num, 'max_drawdown': pct
})

add_par('2. Out-of-sample results and fund fact sheets', 'Heading 1')
add_par(f"The results show a clear split between raw return and risk-adjusted return. Combined Equal Weight grew fastest in annualised return terms, but it also exposed the investor to a {pct(eq['max_drawdown'])} drawdown. NewsLens Risk Parity produced a lower raw return than Equal Weight, but its volatility and drawdown were materially lower. For a product aimed at decision support rather than marketing, that smoother path is important because a fund that investors can stay with is often more useful than one with a higher headline return and deeper interim losses.")
add_par(f"Maximum Sharpe underperformed on risk-adjusted terms. Its annualised volatility of {pct(maxs['annualised_volatility'])} and maximum drawdown of {pct(maxs['max_drawdown'])} show why an optimiser trained on noisy mean returns can create an unstable live product. Minimum Variance sat at the other end of the spectrum: it had the lowest baseline volatility but gave up too much return to be the default growth fund. These contrasts are useful in the app because they teach the user why optimisation method matters.")
add_par('The fact-sheet interpretation is therefore as follows. Equal Weight is a growth benchmark, Minimum Variance is a defensive option, Maximum Sharpe is an informative but unstable comparator, NewsLens Risk Parity is the recommended default because it balances return and drawdown, and NewsLens Breadth-Sentiment is an experimental risk overlay. This language avoids promising that sentiment will always add returns; it shows how the overlay changes the live record and lets the user decide whether the trade-off is acceptable.')

add_fig(FIGS / 'figure_1_growth_of_1_by_fund.png', 'Figure 1. Growth of $1 across the out-of-sample funds.', 6.2)
add_fig(FIGS / 'figure_2_drawdowns_selected_funds.png', 'Figure 2. Drawdown paths for selected funds.', 6.2)

add_par('Table 2. Latest rebalance asset-class weights.', italic=True)
last_tbl = last_wide.reset_index()
for col in ['Crypto','Equity']:
    if col not in last_tbl.columns:
        last_tbl[col] = 0.0
add_table(last_tbl, ['fund','Crypto','Equity'], {'Crypto': pct, 'Equity': pct})
add_fig(FIGS / 'figure_3_crypto_weight_over_time.png', 'Figure 3. Crypto allocation over time for three optimisation methods.', 6.2)

add_par('3. Sentiment index and headline breadth reliability', 'Heading 1')
add_par('The sentiment layer uses the Part A headline panel. Each headline is treated as one document in the corpus. The scoring method is a compact VADER-style finance lexicon with simple negation and booster rules. The compound score is normalised between -1 and +1 and rescaled to a 0-100 Fear & Greed style index, where 50 is neutral. This method is transparent and deployable because the app reads the finished index rather than running a text model in the browser.')
add_par('No-headline ticker-days are treated as neutral rather than dropped. This is conservative because it prevents sectors with sparse news from looking artificially volatile. Within each sector, ticker-day sentiment is equal-weighted across the five stocks. The sector index is standardised within sector and lagged by one trading day before it enters the portfolio rule, so a headline aligned to day t is not used for a same-day trade. Crypto receives no sentiment score because the project headline data covers equities only.')
add_par('NewsLens adds one more test: headline breadth reliability. A sector sentiment signal is less trustworthy when only one or two of the five sector tickers have news on a given day. The overlay therefore multiplies the lagged sector z-score by the square root of the coverage ratio. The square-root form avoids switching the signal off completely, but it reduces the strength of low-coverage sentiment. This makes the fusion rule consistent with the Part A headline coverage, publisher diversity and text-readiness focus.')

sent_sum = sentiment.groupby('sector', as_index=False).agg(mean_index=('sentiment_index','mean'), std_index=('sentiment_index','std'), headlines=('total_headlines','sum')).sort_values('mean_index', ascending=False)
add_par('Table 3. Sector sentiment index summary (top six by mean index).', italic=True)
add_table(sent_sum, ['sector','mean_index','std_index','headlines'], {'mean_index': lambda x: f'{x:.2f}', 'std_index': lambda x: f'{x:.2f}', 'headlines': lambda x: f'{int(x):,}'}, max_rows=6)
add_par('Table 4. Sentiment headline breadth reliability by sector (lowest six by coverage).', italic=True)
add_table(coverage.sort_values('mean_coverage'), ['sector','mean_coverage','mean_headlines','observations'], {'mean_coverage': pct, 'mean_headlines': lambda x: f'{x:.1f}', 'observations': lambda x: f'{int(x):,}'}, max_rows=6)
add_fig(FIGS / 'figure_5_sector_sentiment_index.png', 'Figure 4. Smoothed sector sentiment index for selected sectors.', 6.2)
add_fig(FIGS / 'figure_6_coverage_reliability_by_sector.png', 'Figure 5. Sector headline breadth reliability.', 6.0)

add_par('4. Extension and innovation: headline-breadth-adjusted sentiment fusion', 'Heading 1')
add_par('The innovation is not simply that sentiment is scored. The extension tests whether sentiment can change an investable fund in a disciplined way. The base fund is NewsLens Risk Parity because it is already diversified and relatively stable. At each rebalance, the equity sleeve is tilted toward sectors with stronger lagged and better-covered sentiment signals and away from sectors with weaker signals. The crypto sleeve is left unchanged because the project news data only covers equities.')
add_par(f"The before-vs-after comparison is deliberately reported honestly. NewsLens Breadth-Sentiment returned {pct(overlay['annualised_return'])} versus {pct(base['annualised_return'])} for base NewsLens Risk Parity. Its Sharpe ratio was {num(overlay['sharpe'])} versus {num(base['sharpe'])}. The overlay therefore did not create a large return improvement. However, maximum drawdown improved from {pct(base['max_drawdown'])} to {pct(overlay['max_drawdown'])}, and volatility was slightly lower. The conclusion is nuanced: headline-breadth-adjusted sentiment behaved more like a risk overlay than a return engine.")
add_par('This is a valuable outcome because it avoids overclaiming. Financial headlines are short, noisy and not the same as full articles or analyst forecasts. A signal earns product value only after it is lagged, linked to coverage, and compared against a base portfolio. The current fusion rule is therefore a transparent baseline for further testing, not a finished trading strategy.')

add_par('Table 5. Fusion before-vs-after comparison.', italic=True)
fusion_display = fusion.copy()
for c in ['NewsLens Risk Parity', 'Breadth-Sentiment Overlay']:
    fusion_display[c] = [pct(v) if m != 'Sharpe' else num(v) for m, v in zip(fusion_display['Metric'], fusion_display[c])]
add_table(fusion_display, list(fusion_display.columns))
add_fig(FIGS / 'figure_7_fusion_before_after.png', 'Figure 6. Base Risk Parity versus headline-breadth-adjusted sentiment overlay.', 6.0)
add_fig(FIGS / 'figure_8_risk_return_scatter.png', 'Figure 7. Risk-return scatter across submitted funds.', 5.8)

add_par('5. App and investor journey', 'Heading 1')
add_par('The Streamlit app translates the modelling work into an investor journey. The opening page identifies the best Sharpe fund and key metrics. The fund comparison tab lets the user compare performance metrics, growth paths and risk-return positioning. The fund fact sheet tab lets the user choose a fund, inspect return, volatility, Sharpe, drawdown, latest holdings and crypto allocation over time. The headline signal lab tab shows both tone and coverage, so the user can see whether a sector signal is broadly supported by news flow. The allocation sandbox lets the user combine finished funds into a hypothetical allocation and observe the realised out-of-sample growth path.')
add_par('The implementation follows a lightweight deployment design. The app does not run the sentiment scorer, solve optimisations or download modelling packages on Streamlit Community Cloud. Those steps are handled by scripts/run_part_b.py, which writes fund_returns.csv, fund_weights.csv, sector_sentiment_index.csv and performance_metrics.csv. The app only reads those artifacts. This makes the deployed product faster, more reliable and easier for a marker or client to inspect.')
add_par('The product journey is also designed to make assumptions visible. A user is not only told which fund performed best; they can open the fact sheet, inspect drawdown, view latest holdings, see whether sentiment reliability is strong or weak, and then test whether combining funds would have changed the realised path. That is the NewsLens value proposition: performance evidence is paired with a coverage-aware reliability lens.')

add_par('6. Critical reflection and recommendations', 'Heading 1')
add_par('The strongest aspect of the project is the separation between modelling and deployment. The model script performs the heavy work once, while the app reads saved outputs. This is consistent with a real FinTech workflow because a production user should not wait for a backtest to recompute each time a page loads. It also makes the project reproducible: the same CSVs feed the report and the app.')
add_par('The main limitation is that the current sentiment method is intentionally simple. It uses headlines rather than full articles and a finance-aware lexicon rather than a trained transformer model. This is appropriate for the course data and makes the process transparent, but it means the signal should be interpreted as a noisy proxy for news tone. The mixed fusion result confirms this limitation: the overlay improved downside behaviour slightly but did not clearly improve return or Sharpe.')
add_par('A second limitation is optimiser instability. Maximum Sharpe depends on expected-return estimates, which are noisy in a short sample. The long-only cap reduces extreme allocations, but it cannot remove estimation risk. The app therefore presents Maximum Sharpe as an informative comparison rather than as the recommended product.')
add_par('Three recommendations follow from the evidence. First, use NewsLens Breadth-Sentiment or NewsLens Risk Parity as the default app recommendation only after explaining the difference between them: the overlay slightly improved drawdown, while the base fund remains simpler. Second, keep Minimum Variance as a defensive option for users who prioritise capital preservation over growth. Third, treat the sentiment overlay as experimental until it is tested with richer text features, alternative lags, turnover controls and transaction costs. These recommendations keep the product useful without overstating what a short headline-based sample can prove.')

# Appendices
add_par('Appendix A: Required and supporting output files', 'Heading 1')
artifacts = pd.DataFrame([
    ['fund_returns.csv', 'results/data', 'Daily out-of-sample fund returns, growth and drawdown'],
    ['fund_weights.csv', 'results/data', 'Monthly rebalance weights by fund and asset'],
    ['sector_sentiment_index.csv', 'results/data', 'Daily sector Fear & Greed style sentiment and coverage'],
    ['performance_metrics.csv', 'results/tables', 'Required performance table for report and app'],
    ['current_holdings_top12.csv', 'results/tables', 'Latest fund holdings for fact sheets'],
    ['sector_sentiment_coverage_reliability.csv', 'results/tables', 'Headline breadth reliability table for the sentiment reliability'],
    ['sentiment_fusion_comparison.csv', 'results/tables', 'Base versus headline-breadth-adjusted sentiment overlay comparison'],
], columns=['Artifact','Location','Purpose'])
add_table(artifacts, ['Artifact','Location','Purpose'])

add_par('Appendix B: Figure list', 'Heading 1')
figlist = pd.DataFrame([
    ['Figure B1', 'figure_1_growth_of_1_by_fund.png', 'Growth of $1 across funds'],
    ['Figure B2', 'figure_2_drawdowns_selected_funds.png', 'Drawdown paths for selected funds'],
    ['Figure B3', 'figure_3_crypto_weight_over_time.png', 'Portfolio weights over time across methods'],
    ['Figure B4', 'figure_4_sharpe_by_fund.png', 'Sharpe ratio comparison'],
    ['Figure B5', 'figure_5_sector_sentiment_index.png', 'Sentiment-index time series'],
    ['Figure B6', 'figure_6_coverage_reliability_by_sector.png', 'Sentiment headline breadth reliability'],
    ['Figure B7', 'figure_7_fusion_before_after.png', 'Fusion before-vs-after figure'],
    ['Figure B8', 'figure_8_risk_return_scatter.png', 'Return-vs-risk figure'],
], columns=['Label','File','Interpretation'])
add_table(figlist, ['Label','File','Interpretation'])

add_par('References', 'Heading 1')
refs = [
    'Hutto, CJ & Gilbert, E 2014, "VADER: A parsimonious rule-based model for sentiment analysis of social media text", Proceedings of the International AAAI Conference on Web and Social Media.',
    'Markowitz, H 1952, "Portfolio selection", The Journal of Finance, vol. 7, no. 1, pp. 77-91.',
    'Sharpe, WF 1966, "Mutual fund performance", The Journal of Business, vol. 39, no. 1, pp. 119-138.',
    'UNSW Business School 2026a, Week 4: Equity Data - The Data Factory Floor, FINS3645 Financial Market Data Design & Analysis lecture slides.',
    'UNSW Business School 2026b, Week 5: Out-of-Sample Portfolios, FINS3645 Financial Market Data Design & Analysis lecture slides.',
    'UNSW Business School 2026c, Week 7: Financial News and Handling Text-Based Data, FINS3645 Financial Market Data Design & Analysis lecture slides.',
    'UNSW Business School 2026d, Week 8: Sentiment Analytics with VADER, FINS3645 Financial Market Data Design & Analysis lecture slides.',
    'UNSW Business School 2026e, Week 9: A Fear and Greed Index from News Headlines, FINS3645 Financial Market Data Design & Analysis lecture slides.',
]
for ref in refs:
    add_par(ref)

out = REPORT / 'report.docx'
doc.save(out)
print(out)
