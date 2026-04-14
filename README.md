# Macroeconomic Factor Analysis using PCA
### Discovering the Hidden Patterns Behind How 108 Economies Work

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square&logo=python)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Machine%20Learning-orange?style=flat-square)](https://scikit-learn.org)
[![Data Source](https://img.shields.io/badge/Data-World%20Bank%20Open%20Data-1565C0?style=flat-square)](https://data.worldbank.org)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

---

## What This Project Is About

Every country has an economy, and economists track it using many different numbers — how fast it is growing, how high prices are rising (inflation), how much the government owes, how much people earn, how much the country trades with the world, and more.

This project takes **10 such economic measurements** for **108 countries** from the **World Bank** and asks a simple but powerful question:

> **"Are there a few hidden patterns that explain most of the differences between countries — and what are those patterns?"**

To answer that, we use a machine learning technique called **PCA (Principal Component Analysis)**. Think of PCA like this: instead of describing every country with 10 different numbers, we find 3–4 summary scores that capture most of the important information. Less noise, more signal.

The answer turns out to be surprisingly clean: **4 fundamental patterns explain 68% of all economic variation across countries**, and each pattern corresponds to a real economic concept.

---

## The 4 Patterns We Found

| Pattern | % of Variation Explained | What it Measures |
|---------|--------------------------|-----------------|
| **Factor 1: Wealth & Stability** | 25.4% | Is this a rich, high-savings, trade-surplus economy? (Qatar, Norway) or a poor, high-debt, high-unemployment one? (Mali, Mozambique) |
| **Factor 2: Inflation & Fiscal Stress** | 17.2% | Is this economy fighting high inflation and government debt? (Argentina, Turkey) or is it stable and disciplined? (Singapore, Germany) |
| **Factor 3: Trade Openness** | 14.1% | Is this a small, highly open, trade-dependent economy? (Singapore 325% trade/GDP, UAE 178%) or a large, more self-contained one? (USA 27%) |
| **Factor 4: Growth Momentum** | 11.6% | Is this economy growing fast right now? (India 8.7%, Chile 11.7%) or slowing down? |

> Together, these 4 patterns explain **68% of all the differences** between the 108 countries. The remaining 32% is noise, country-specific quirks, and measurement variation.

---

## The Data

- **Source**: [World Bank Open Data](https://data.worldbank.org/) — one of the most trusted sources of economic statistics globally
- **Time period**: 2021–2022 (post-COVID recovery period)
- **Countries**: 108, spanning all income levels — from Qatar ($120,000 GNI per capita) to Central African Republic ($980)
- **Indicators**: 10 macro variables covering growth, inflation, trade, debt, employment, and investment

| Indicator | What it tells us |
|-----------|-----------------|
| GDP Growth (%) | How fast the economy is expanding |
| Inflation (%) | How fast prices are rising |
| Current Account (% of GDP) | Whether a country earns more from the world than it spends |
| Trade Openness (% of GDP) | How integrated the country is in global trade |
| FDI Inflows (% of GDP) | How much foreign investment the country attracts |
| Government Debt (% of GDP) | How indebted the government is |
| Unemployment (%) | What fraction of the workforce is jobless |
| GNI per Capita (PPP) | Average income adjusted for cost of living |
| Gross Savings (% of GDP) | How much the economy saves vs consumes |
| Lending Rate (%) | The interest rate at which banks lend |

---

## Step 1 — Data Quality Check

Before any analysis, we always check for missing data. Not every country reports every indicator every year.

![Missing Value Analysis](assets/01_missing_values.png)

**What this chart shows:** The left chart shows what percentage of countries are missing data for each indicator. The Lending Rate is missing for about 14% of countries (mostly fragile states and war-affected economies). The right heatmap shows which specific countries have the most gaps — Afghanistan, Yemen, Lebanon, and Myanmar have the most incomplete data, which is expected given their political and economic instability.

**What we did about it:** We filled missing values with the median of each column. This is the standard practice — using the median instead of the mean because extreme outliers (like Venezuela's 1,588% inflation) would distort the mean badly.

---

## Step 2 — Understanding Each Indicator

Before running PCA, we look at how each indicator is distributed across countries.

![Distributions of Macro Indicators](assets/02_distributions.png)

**What this chart shows:** Each small chart is a histogram — it shows how many countries fall at each level of that indicator. A few key observations:

- **Inflation** is heavily right-skewed — most countries have moderate inflation, but a small number (Argentina, Venezuela, Lebanon, Ethiopia) have extreme inflation that pulls the average up
- **GNI per Capita** spans a huge range from under $1,000 to over $100,000 — this is why we apply a log transformation before PCA
- **GDP Growth** in 2021 shows many countries with high positive growth — this is the post-COVID bounce-back effect

---

## Step 3 — How Correlated Are the Indicators?

PCA works best when indicators are correlated with each other — because correlation means redundancy, and redundancy can be compressed.

![Correlation Matrix](assets/03_correlation_heatmap.png)

**What this chart shows:** Each square shows the correlation between two indicators, from -1 (opposite directions) to +1 (move together). Key observations:

- **GNI per Capita and Gross Savings** are strongly positively correlated (0.55) — richer countries tend to save more
- **Lending Rate and GNI per Capita** are strongly negatively correlated (-0.60) — richer countries have lower borrowing costs
- **Unemployment and Gross Savings** are negatively correlated — high unemployment countries tend to save less
- These strong correlations are exactly what makes PCA effective here — the 10 indicators are not independent; they share a lot of information

---

## Step 4 — The PCA Analysis: How Many Patterns Exist?

This is the core of the project. The scree plot answers: "How many hidden patterns are worth keeping?"

![Scree Plot](assets/04_scree_plot.png)

**What this chart shows:**

The **left chart (Scree Plot)** shows how much information each pattern captures:
- Pattern 1 captures 25.4% of all variation
- Pattern 2 captures another 17.2%
- Each additional pattern captures less and less

The **right chart (Cumulative Variance)** shows the total information retained as you add more patterns:
- With just 2 patterns: 42.6% of all information retained
- With 4 patterns (green dashed line = Kaiser criterion): 68.3%
- With 7 patterns: 91%

**The Kaiser criterion** (a standard statistical rule) says: keep only patterns with an eigenvalue greater than 1. This gives us **4 patterns to retain** — each one is more informative than any single original indicator.

---

## Step 5 — What Does Each Pattern Actually Mean?

This is where the analysis gets economically interesting.

![Feature Loadings Heatmap](assets/05_loadings_heatmap.png)

**What this chart shows:** Each row is one of our 10 original indicators. Each column is one of our 4 discovered patterns. The colour and number in each cell shows how strongly that indicator contributes to that pattern.

**Reading the colours:**
- **Red** = strong positive contribution (when this pattern score is high, this indicator is also high)
- **Blue** = strong negative contribution (when this pattern score is high, this indicator is low)
- **Near zero (white)** = this indicator does not contribute much to this pattern

**Pattern 1 (PC1) — Wealth & External Balance:**
GNI per Capita (+0.50), Gross Savings (+0.49), Current Account (+0.48) are all strongly positive. Lending Rate (-0.27) and Unemployment (-0.19) are negative. Translation: countries that score high on PC1 are wealthy, save a lot, run trade surpluses, have low borrowing costs, and low unemployment. This perfectly describes Norway, Singapore, Germany, and the GCC states.

**Pattern 2 (PC2) — Inflation & Fiscal Stress:**
High inflation and FDI are positive contributors. Countries scoring high here experience high inflation but also attract foreign investment — a mix seen in fast-growing but volatile economies like Turkey during 2021–2022.

**Pattern 3 (PC3) — Trade & Capital Openness:**
Trade Openness and FDI dominate. High scores = small, highly open, trade-dependent economies like Singapore (325% trade/GDP), UAE, and Bahrain.

**Pattern 4 (PC4) — Growth Momentum:**
GDP Growth is the dominant contributor. Countries scoring high are simply growing fast — India (8.7%), Chile (11.7%).

---

## Step 6 — Countries in Factor Space (Biplot)

Now we plot all 108 countries using just their first two pattern scores. Countries near each other in this chart are economically similar.

![Biplot of 108 Countries](assets/06_biplot_pc1_pc2.png)

**What this chart shows:**
- Each dot is a country, coloured by World Bank income group (blue = high income, green = upper middle, orange = lower middle, red = low income)
- The **red arrows** show how each original indicator pulls countries in different directions
- Countries far to the **right** score high on PC1 (wealthy, surplus economies): Norway, Qatar, Singapore, Switzerland
- Countries far to the **left** score low on PC1 (poor, high-unemployment, high lending rate economies): Niger, Mali, Mozambique
- Countries at the **top** score high on PC2 (high inflation): Argentina, Venezuela, Turkey, Lebanon
- Countries at the **bottom** are stable and low-inflation: Japan, Singapore, UAE

**The income group separation is remarkably clean** — even though income group was never given to the PCA algorithm, blue dots (high income) cluster clearly in the top-right, and red dots (low income) cluster in the bottom-left. This validates that PC1 is genuinely capturing a real economic dimension.

---

## Step 7 — Country Rankings on Each Pattern

Which countries rank highest and lowest on each factor?

![Country Rankings](assets/07_country_pc_scores.png)

**What this chart shows:** For each of the first 3 patterns, we show the 10 highest and 10 lowest scoring countries. Key observations:

- **PC1 (Wealth)**: Qatar, Norway, Singapore, Switzerland at the top. Niger, Mali, Afghanistan at the bottom. This maps almost perfectly to the traditional developed vs developing divide.
- **PC2 (Inflation/Fiscal Stress)**: Venezuela and Argentina dominate the top — both experiencing severe inflation. Japan, Singapore, UAE at the bottom — all famously stable economies.
- **PC3 (Trade Openness)**: Singapore (325% trade/GDP), Hong Kong, UAE, Bahrain at the top — all small, open Gulf or city-state economies. Large continental economies (USA, Brazil, India) score low because most of their economic activity is internal.

---

## Step 8 — Do Richer Countries Score Differently?

![Violin Plots by Income Group](assets/08_income_violin.png)

**What this chart shows:** Violin plots show the full spread of pattern scores within each income group. The wider the shape, the more countries fall at that score.

- **PC1 (left chart)**: The separation by income group is nearly perfect. High income countries overwhelmingly score positive on PC1. Low income countries overwhelmingly score negative. This is the strongest validation that PC1 genuinely measures wealth and economic stability.
- **PC2 (right chart)**: More mixed — high inflation can hit any income group, though it is most common in lower-middle and upper-middle income countries.

---

## GCC & MENA Regional Spotlight

One of the most analytically interesting findings: Gulf states occupy a very distinct and consistent position in the global economic factor space.

![GCC MENA Spotlight](assets/09_gcc_mena_spotlight.png)

**What this chart shows:** GCC countries (orange stars) are highlighted against all 108 countries (gray) and selected global reference peers (blue dots).

**Key GCC observations:**
- All 6 GCC states (Saudi Arabia, UAE, Qatar, Kuwait, Bahrain, Oman) score high on PC1 — driven by high GNI per capita and current account surpluses from hydrocarbon revenues
- Qatar scores the highest of all GCC states on PC1, consistent with its position as the world's highest GNI per capita country at $120,000 PPP
- UAE and Bahrain score distinctly high on PC3 (Trade Openness) due to their role as regional trade and financial hubs
- GCC countries cluster near Singapore and Norway — economies that share the characteristics of high-income, open, surplus economic models

**Comparison with MENA peers:**
- Egypt, Morocco, Jordan score much lower on PC1 — reflecting their developing economy status despite being geographically close to the Gulf
- Turkey scores high on PC2 (Inflation stress) — reflecting its currency and inflation crisis during 2021–2022
- The GCC vs non-GCC MENA divide in this chart is striking and economically meaningful

---

## How to Run This Yourself

```bash
# 1. Clone the repo
git clone https://github.com/pratmo/macro-pca-worldbank.git
cd macro-pca-worldbank

# 2. Install dependencies
pip install -r requirements.txt

# 3. Open the notebook
jupyter notebook notebook/macro_factor_pca.ipynb
```

Run each cell from top to bottom. All 9 charts will be generated and saved to the `assets/` folder automatically.

**To refresh with the latest World Bank data (optional):**
```bash
pip install wbgapi
```
Then in the notebook, call `refresh_from_api()` at the data loading cell instead of loading the bundled CSV.

---

## Project Structure

```
macro-pca-worldbank/
│
├── notebook/
│   └── macro_factor_pca.ipynb    ← The full analysis — run this
│
├── data/
│   └── worldbank_macro_data.csv  ← 108 countries × 10 indicators (bundled, reproducible)
│
├── assets/                       ← All 9 charts (auto-saved when notebook runs)
│   ├── 01_missing_values.png
│   ├── 02_distributions.png
│   ├── 03_correlation_heatmap.png
│   ├── 04_scree_plot.png
│   ├── 05_loadings_heatmap.png
│   ├── 06_biplot_pc1_pc2.png
│   ├── 07_country_pc_scores.png
│   ├── 08_income_violin.png
│   └── 09_gcc_mena_spotlight.png
│
├── src/
│   └── pca_utils.py              ← Reusable functions: plot_scree, plot_loadings, plot_biplot
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Tools Used

| Tool | Purpose |
|------|---------|
| Python 3.10 | Core language |
| pandas | Data loading, cleaning, manipulation |
| numpy | Numerical operations, log transforms |
| scikit-learn | PCA, StandardScaler, SimpleImputer |
| matplotlib | All static charts |
| seaborn | Heatmaps, violin plots |
| wbgapi *(optional)* | Live data refresh from World Bank API |

---

## Author

**Prathik** — M.Sc. Data Science, Symbiosis International University (2026)
Mumbai, India | Open to Data Science, ML, and Quantitative Research roles

[GitHub: @pratmo](https://github.com/pratmo)

---

*Data: World Bank Open Data (CC BY 4.0) | Analysis: scikit-learn | April 2026*
