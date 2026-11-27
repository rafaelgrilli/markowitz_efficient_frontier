import streamlit as st
from yahooquery import Ticker
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import date, datetime
import scipy.optimize as sco
from sklearn.covariance import LedoitWolf

# ==============================================================================
# ⚙️ ESTILO E IDENTIDADE (DENSIDADE ANALÍTICA)
# ==============================================================================
st.set_page_config(page_title="Grilli Analytics | Institutional Terminal", layout="wide")

st.markdown("""
    <style>
    [data-testid="stMetric"] {
        background-color: rgba(28, 131, 225, 0.05);
        padding: 15px; border-radius: 8px; border: 1px solid rgba(28, 131, 225, 0.1);
    }
    .stButton>button {
        background: linear-gradient(90deg, #1e3a8a 0%, #3b82f6 100%);
        color: white; font-weight: bold; width: 100%; height: 3.5em; border: none;
    }
    .nota-metrica { font-size: 0.85rem; color: #666; font-style: italic; margin-top: -10px; margin-bottom: 15px; }
    .secao-titulo { color: #1e3a8a; font-weight: bold; border-bottom: 2px solid #1e3a8a; padding-bottom: 5px; margin-bottom: 20px; }
    </style>
    """, unsafe_allow_html=True)

st.title("Terminal Quantitativo v8.1: Institutional Asset Suite")
st.write("Black-Litterman Framework | Markowitz Frontier | Walk-Forward Validation")
st.write("---")

MAX_ASSETS = 20          # v8.1: universo ampliado de 10 para 20 ativos
RISK_AVERSION = 3.0      # λ do CAPM reverso
SEED = 42                # v8.1: semente fixa — bootstrap, Monte Carlo e reinicializações reprodutíveis

# ==============================================================================
# 🔢 CORE FUNCTIONS
# ==============================================================================

def get_market_weights(rets):
    """
    Pesos de equilíbrio por volatilidade inversa (proxy, na ausência de market cap).

    v8.1: recebe RETORNOS, não preços. Na v8.0 o walk-forward passava retornos a
    uma função que aplicava pct_change() de novo (retorno do retorno); qualquer
    retorno zero — frequente com ffill em feriados — gerava inf/NaN no prior.
    """
    vols = rets.std()
    inv_vol = 1 / vols
    w = inv_vol / inv_vol.sum()
    return w.values


def equilibrium_prior(cov, rets, rf):
    """
    v8.1: prior de equilíbrio em RETORNO TOTAL: π_total = rf + λ·Σ·w_mkt.

    λ·Σ·w_mkt é prêmio de excesso sobre a taxa livre. Na v8.0 esse prêmio era
    tratado como retorno total e o Sharpe subtraía rf de novo, o que, sem nenhuma
    view, já afastava o Máximo Sharpe da carteira de equilíbrio. Com o rf somado,
    o prior fica na mesma unidade das views (retornos absolutos) e, sem views e
    sem limite de concentração ativo, o Máximo Sharpe recupera w_mkt.
    """
    w_mkt = get_market_weights(rets)
    pi = rf + RISK_AVERSION * (cov @ w_mkt)
    return pd.Series(pi, index=rets.columns)


def calculate_stats(weights, mu, cov_mat, rf):
    """
    Tríade fundamental de métricas de portfólio.
    Retorna (retorno esperado, volatilidade, Sharpe) anualizados.
    - mu: retornos esperados Black-Litterman (totais, anualizados)
    - cov_mat: covariância anualizada (Ledoit-Wolf)
    - rf: taxa livre de risco anualizada (hurdle rate do mandato)
    """
    p_ret = np.sum(mu * weights)
    p_vol = np.sqrt(weights.T @ cov_mat @ weights)
    p_sharpe = (p_ret - rf) / p_vol if p_vol > 0 else 0
    return p_ret, p_vol, p_sharpe


def risk_parity_objective(weights, cov_mat):
    """
    Função objetivo para Risk Parity (Maillard, Roncalli & Teiletche, 2010).

    v8.1: usa contribuições RELATIVAS (RC_i / σp, que somam 1) contra o alvo 1/N.
    A função fica adimensional e com escala estável para qualquer N, o que torna
    o critério de parada (ftol) do SLSQP independente do nível de volatilidade.
    """
    p_vol = np.sqrt(weights.T @ cov_mat @ weights)
    rc_rel = weights * (cov_mat @ weights) / p_vol ** 2
    return np.sum(np.square(rc_rel - 1 / len(weights)))


def risk_contributions(weights, cov_mat):
    """
    Decompõe a volatilidade total em contribuições percentuais por ativo (soma = 1).
    """
    p_vol = np.sqrt(weights.T @ cov_mat @ weights)
    rc = weights * (cov_mat @ weights) / p_vol
    return rc / rc.sum()


def black_litterman_full(mu_prior, cov, views_dict, confidences=None, tau=0.05):
    """
    Implementação do modelo Black-Litterman (He & Litterman, 1999).

    Fórmula posterior (Theil):
    μ_BL = [(τΣ)⁻¹ + P'Ω⁻¹P]⁻¹ · [(τΣ)⁻¹π + P'Ω⁻¹Q]

    - P: matriz de seleção (views absolutas: uma linha por ativo com view)
    - Q: retornos absolutos anualizados das views
    - Ω: diagonal, Ω_ii = (P_i τΣ P_i') / confiança
    O prior π vem em retorno total (ver equilibrium_prior), na mesma unidade de Q.
    """
    n = len(mu_prior)
    if not views_dict:
        return mu_prior, cov

    assets = list(mu_prior.index)
    valid_views = {k: v for k, v in views_dict.items() if k in assets}
    if not valid_views:
        return mu_prior, cov

    P = np.zeros((len(valid_views), n))
    Q = np.zeros(len(valid_views))
    omega_diag = []

    for i, (asset, view_val) in enumerate(valid_views.items()):
        idx = assets.index(asset)
        P[i, idx] = 1
        Q[i] = view_val
        conf = confidences.get(asset, 0.5) if confidences else 0.5
        omega_diag.append((P[i] @ (tau * cov) @ P[i].T) / conf)

    omega = np.diag(omega_diag)
    inv_prior = np.linalg.inv(tau * cov)
    inv_omega = np.linalg.inv(omega)

    term1 = np.linalg.inv(inv_prior + P.T @ inv_omega @ P)
    mu_bl = term1 @ (inv_prior @ mu_prior.values + P.T @ inv_omega @ Q)

    return pd.Series(mu_bl, index=assets), cov


def optimize_with_turnover(mu, cov, rf, t_cost, w_hold, cap):
    """
    v8.1: Máximo Sharpe líquido de custo, com turnover em formulação SUAVE.

    O termo |w − w_hold| não é diferenciável, e o SLSQP depende de gradiente;
    na v8.0 isso elevava as falhas de convergência à medida que N crescia.
    Aqui o turnover vira variável auxiliar u ≥ |w − w_hold|, imposta por duas
    restrições lineares (u ≥ w − w_hold e u ≥ w_hold − w). No ótimo, u_i = |w_i − w_hold_i|.

    Variáveis: x = [w (N), u (N)]
        min  −(μ'w − c·Σu − rf) / √(w'Σw)
        s.a. Σw = 1;  0 ≤ w ≤ cap;  u ≥ 0;  u ≥ ±(w − w_hold)
    Gradientes analíticos da função objetivo e das restrições.
    """
    n = len(mu)
    mu = np.asarray(mu)
    eye = np.eye(n)

    def obj(x):
        w, u = x[:n], x[n:]
        v = np.sqrt(w @ cov @ w)
        return -(mu @ w - t_cost * u.sum() - rf) / v

    def jac(x):
        w, u = x[:n], x[n:]
        sw = cov @ w
        v = np.sqrt(w @ sw)
        num = mu @ w - t_cost * u.sum() - rf
        g_w = -(mu / v - num * sw / v ** 3)
        g_u = np.full(n, t_cost / v)
        return np.concatenate([g_w, g_u])

    cons = [
        {'type': 'eq',   'fun': lambda x: x[:n].sum() - 1,
         'jac': lambda x: np.concatenate([np.ones(n), np.zeros(n)])},
        {'type': 'ineq', 'fun': lambda x: x[n:] - (x[:n] - w_hold),
         'jac': lambda x: np.hstack([-eye, eye])},
        {'type': 'ineq', 'fun': lambda x: x[n:] + (x[:n] - w_hold),
         'jac': lambda x: np.hstack([eye, eye])},
    ]
    bnds = [(0, cap)] * n + [(0, None)] * n

    w0 = np.clip(w_hold, 0, cap) if w_hold.sum() > 0 else np.full(n, 1 / n)
    w0 = w0 / w0.sum()
    x0 = np.concatenate([w0, np.abs(w0 - w_hold)])

    res = sco.minimize(obj, x0, jac=jac, bounds=bnds, constraints=cons,
                       method='SLSQP', options={'ftol': 1e-10, 'maxiter': 1000})
    return res.x[:n], res.success


def rolling_backtest(rets, rf, t_cost, views, confs, cap, window=252, rebalance=21):
    """
    Walk-Forward Validation com rebalanceamento a cada ~21 pregões.

    - Treino (252 pregões): Σ via Ledoit-Wolf, prior de equilíbrio e posterior BL
    - Teste (~21 pregões): pesos aplicados fora da amostra

    v8.1 — realização mais fiel:
    - Buy-and-hold dentro da janela: os pesos derivam com os preços (a v8.0
      rebalanceava implicitamente todo dia para pesos constantes).
    - Custo de transação DEDUZIDO do retorno realizado no dia do rebalanceamento,
      sobre o turnover efetivo contra a carteira derivada (na v8.0 o custo só
      entrava na função objetivo).
    - Carteira inicial em caixa: a montagem da primeira carteira paga custo.
    - Última janela parcial incluída.

    As views BL são mandato ex-ante (IPS), constantes em toda a simulação.
    Em caso de não convergência, mantém a carteira derivada (hold strategy).
    """
    n_assets = rets.shape[1]
    w_hold = np.zeros(n_assets)          # Posição corrente (começa em caixa)
    port_rets, dates = [], []
    convergence_failures = 0
    n_windows = 0
    turnover_log = []

    for i in range(window, len(rets), rebalance):
        train = rets.iloc[i - window:i]
        test = rets.iloc[i:i + rebalance]
        if len(test) == 0:
            break
        n_windows += 1

        cov = LedoitWolf().fit(train).covariance_ * 252
        prior = equilibrium_prior(cov, train, rf)
        mu_bl, cov_bl = black_litterman_full(prior, cov, views, confs)

        w_new, ok = optimize_with_turnover(mu_bl.values, cov_bl, rf, t_cost, w_hold, cap)
        if not ok:
            convergence_failures += 1
            # Hold strategy; na primeira janela (ainda em caixa), equal-weight
            w_new = w_hold.copy() if w_hold.sum() > 0 else np.full(n_assets, 1 / n_assets)

        turnover = np.abs(w_new - w_hold).sum()
        turnover_log.append(turnover)
        cost = t_cost * turnover

        # Buy-and-hold na janela de teste
        growth = (1 + test).cumprod().values               # T × N
        value = growth @ w_new                              # Valor da carteira (base 1)
        value_prev = np.concatenate([[1.0], value[:-1]])
        r_test = value / value_prev - 1
        r_test[0] = (1 - cost) * (1 + r_test[0]) - 1        # Custo no dia do rebalanceamento

        port_rets.extend(r_test.tolist())
        dates.extend(test.index.tolist())

        w_hold = (w_new * growth[-1]) / value[-1]           # Pesos derivados ao fim da janela

    series = pd.Series(port_rets, index=pd.to_datetime(dates))
    diag = {
        'falhas': convergence_failures,
        'janelas': n_windows,
        'turnover_medio': float(np.mean(turnover_log[1:])) if len(turnover_log) > 1 else np.nan,
    }
    return series, diag


def max_feasible_return(mu, cap):
    """Maior retorno atingível com long-only, Σw = 1 e w ≤ cap (preenchimento guloso)."""
    remaining, r = 1.0, 0.0
    for m in np.sort(np.asarray(mu))[::-1]:
        take = min(cap, remaining)
        r += take * m
        remaining -= take
        if remaining <= 1e-12:
            break
    return r


def efficient_frontier_parametric(mu, cov_mat, cap, r_start, n_points=150):
    """
    Fronteira eficiente via target-return sweep (Markowitz com restrições).

    v8.1: o sweep vai do retorno da carteira de mínima variância até o maior
    retorno atingível sob o limite de concentração — só o ramo eficiente, sem
    alvos inviáveis. A v8.0 varria de 0,8·min(μ) a 1,1·max(μ), com parte dos
    alvos fora do conjunto viável.
    """
    n = len(mu)
    mu_arr = np.asarray(mu)
    bnds = tuple((0, cap) for _ in range(n))
    cons_sum = {'type': 'eq', 'fun': lambda x: np.sum(x) - 1}

    r_end = max_feasible_return(mu_arr, cap)
    targets = np.linspace(r_start, r_start + 0.999 * (r_end - r_start), n_points)

    front_vols, front_rets = [], []
    w0 = np.full(n, 1 / n)
    for target in targets:
        cons = [cons_sum, {'type': 'eq', 'fun': lambda x, t=target: mu_arr @ x - t}]
        res = sco.minimize(
            lambda w: np.sqrt(w @ cov_mat @ w), w0,
            bounds=bnds, constraints=cons, method='SLSQP',
            options={'ftol': 1e-10, 'maxiter': 1000}
        )
        if res.success:
            front_vols.append(res.fun)
            front_rets.append(target)
            w0 = res.x
    return np.array(front_vols), np.array(front_rets)


def project_capped_simplex(w, cap):
    """Impõe w ≤ cap redistribuindo o excedente proporcionalmente entre os demais."""
    w = w.copy()
    for _ in range(len(w)):
        over = w > cap
        if not over.any():
            break
        excess = (w[over] - cap).sum()
        w[over] = cap
        free = w < cap
        if w[free].sum() > 0:
            w[free] += excess * w[free] / w[free].sum()
        else:
            w[free] += excess / free.sum()
    return w


def bootstrap_sharpe_ci(returns, rf, n_boot=1000, ci=0.95, seed=SEED):
    """
    IC do Sharpe via bootstrap não paramétrico (reamostragem com reposição).
    v8.1: semente fixa para resultados reprodutíveis entre execuções.
    """
    rng = np.random.default_rng(seed)
    sharpes = []
    n = len(returns)
    for _ in range(n_boot):
        sample = rng.choice(returns, size=n, replace=True)
        ann_r = sample.mean() * 252
        ann_v = sample.std() * np.sqrt(252)
        if ann_v > 0:
            sharpes.append((ann_r - rf) / ann_v)
    alpha = (1 - ci) / 2
    return (np.mean(sharpes),
            np.percentile(sharpes, alpha * 100),
            np.percentile(sharpes, (1 - alpha) * 100))


def bootstrap_maxdd_ci(returns, n_boot=1000, ci=0.95, seed=SEED):
    """
    IC do Max Drawdown via bootstrap. A reamostragem i.i.d. quebra a dependência
    serial e tende a subestimar drawdowns em períodos de tendência.
    """
    rng = np.random.default_rng(seed + 1)
    mdd_samples = []
    n = len(returns)
    for _ in range(n_boot):
        sample = rng.choice(returns, size=n, replace=True)
        cum = np.cumprod(1 + sample)
        mdd_samples.append((cum / np.maximum.accumulate(cum) - 1).min())
    alpha = (1 - ci) / 2
    return (np.mean(mdd_samples),
            np.percentile(mdd_samples, alpha * 100),
            np.percentile(mdd_samples, (1 - alpha) * 100))


def safe_optimize(obj_fn, n_assets, cap, seed=SEED):
    """
    Wrapper de otimização com fallback por reinicialização múltipla.
    1. SLSQP a partir de equally-weighted
    2. Se falhar: 10 reinicializações Dirichlet(1,...,1), projetadas no simplex com teto
    v8.1: teto de concentração parametrizável e semente fixa.
    """
    rng = np.random.default_rng(seed)
    w0 = np.full(n_assets, 1 / n_assets)
    bnds = tuple((0, cap) for _ in range(n_assets))
    cons = {'type': 'eq', 'fun': lambda x: np.sum(x) - 1}

    res = sco.minimize(obj_fn, w0, bounds=bnds, constraints=cons,
                       method='SLSQP', options={'ftol': 1e-10, 'maxiter': 1000})
    if not res.success:
        best = res
        for _ in range(10):
            w_rand = project_capped_simplex(rng.dirichlet(np.ones(n_assets)), cap)
            r2 = sco.minimize(obj_fn, w_rand, bounds=bnds, constraints=cons,
                              method='SLSQP', options={'ftol': 1e-10, 'maxiter': 1000})
            if (r2.success and (not best.success or r2.fun < best.fun)) or \
               (not best.success and not r2.success and r2.fun < best.fun):
                best = r2
        res = best
    return res, res.success


def to_local_day(d):
    """
    v8.1: normaliza o índice de datas do yahooquery, que pode misturar
    datetime.date (pregões fechados) e Timestamps com fuso (pregão corrente).
    Usa a data local de cada registro, para alinhar ativos BR e EUA no mesmo dia.
    """
    if isinstance(d, datetime):
        return pd.Timestamp(d.date())
    return pd.Timestamp(d)


# ==============================================================================
# 🎛️ PAINEL DE CONFIGURAÇÃO (CENTRALIZADO)
# ==============================================================================

st.markdown("<div class='secao-titulo'>1. PARÂMETROS DE MERCADO E MANDATO</div>", unsafe_allow_html=True)
c1, c2, c3, c4 = st.columns([2, 1, 1, 1])

with c1:
    tickers_in = st.text_input(
        "Universo de Ativos:",
        "VALE3.SA, ITSA4.SA, BBAS3.SA, GOAU4.SA, CSAN3.SA",
        help=(
            "Tickers via Yahoo Finance. "
            "Brasil: sufixo .SA (ex: PETR4.SA) | EUA: ticker puro (ex: AAPL) | "
            "Crypto: Ticker-USD (ex: BTC-USD). "
            f"Até {MAX_ASSETS} ativos. A covariância é estimada por Ledoit-Wolf, que mantém "
            "a matriz bem condicionada nessa escala; o limite prático passa a ser o histórico "
            "comum — o ativo com série mais curta define o início da amostra."
        )
    )
    # v8.1: remove entradas vazias e duplicatas, preservando a ordem
    tickers = list(dict.fromkeys(t.strip().upper() for t in tickers_in.split(",") if t.strip()))

with c2:
    rf_rate = st.number_input(
        "Risk-Free (Anual %):", 0.0, 20.0, 10.75,
        help=(
            "Taxa livre de risco anualizada (CDI/Selic para BRL; T-Bills para USD). "
            "Entra em dois pontos: no prior de equilíbrio (π = rf + λΣw_mkt) e no "
            "Sharpe = (E[Rp] − rf) / σp."
        )
    ) / 100

with c3:
    t_cost = st.slider(
        "Custo de Transação (bps):", 0, 100, 10,
        help=(
            "Custo por unidade de turnover, em basis points (1 bps = 0,01%). "
            "Entra na função objetivo do walk-forward (desincentiva rotação induzida por "
            "ruído) e é deduzido do retorno realizado em cada rebalanceamento. "
            "Referência: corretagem institucional BR ~5-15 bps; com impacto de mercado, ~20-50 bps."
        )
    ) / 10000

with c4:
    s_date = st.date_input(
        "Início da Série:", date(2020, 1, 1),
        help=(
            "Séries longas (5+ anos) reduzem a variância do estimador de covariância, mas "
            "podem misturar regimes; séries curtas capturam o regime corrente com mais ruído. "
            "O walk-forward consome 252 pregões de treino antes da primeira janela de teste."
        )
    )

st.markdown("<div class='secao-titulo'>2. BENCHMARK E CONFIGURAÇÕES AVANÇADAS</div>", unsafe_allow_html=True)
b1, b2, b3, b4 = st.columns(4)

with b1:
    bench_options = {
        "IBOVESPA (^BVSP)":       "^BVSP",
        "S&P 500 (^GSPC)":        "^GSPC",
        "MSCI World (URTH)":      "URTH",
        "IRF-M Prefixados (IRFM11.SA)": "IRFM11.SA",
        "Personalizado":          "__custom__"
    }
    bench_label = st.selectbox(
        "Benchmark:", list(bench_options.keys()), index=0,
        help=(
            "Referência para Information Ratio e Tracking Error. "
            "IR = (Rp − Rb) / TE, com TE = desvio-padrão anualizado do excesso de retorno diário."
        )
    )

with b2:
    custom_bench = ""
    if bench_label == "Personalizado":
        custom_bench = st.text_input(
            "Ticker do benchmark:", "^BVSP",
            help="Qualquer ticker válido no Yahoo Finance. Ex: ^BVSP, ^GSPC, BOVA11.SA, SPY."
        ).strip().upper()
    else:
        st.info(f"Benchmark selecionado: **{bench_options[bench_label]}**")

with b3:
    # v8.1: teto de concentração parametrizável; padrão escala com o tamanho do universo
    n_sel = max(len(tickers), 1)
    default_cap = int(round(100 * min(0.5, max(0.2, 2.5 / n_sel))))
    max_w_pct = st.slider(
        "Peso máximo por ativo (%):", 5, 100, default_cap,
        help=(
            "Limite superior de cada peso em todas as otimizações (Máximo Sharpe, Mínima "
            "Variância, Paridade de Risco, fronteira e walk-forward). Com universos grandes, "
            "um teto frouxo leva o Máximo Sharpe a soluções de canto com poucos ativos. "
            "Padrão: 50% até 5 ativos, 2,5/N entre 5 e 12, e 20% acima disso. "
            "Precisa ser ≥ 1/N para o problema ser viável."
        )
    )

with b4:
    run_bootstrap = st.checkbox(
        "Calcular ICs Bootstrap (95%)", value=True,
        help=(
            "Intervalos de confiança para Sharpe e Max Drawdown via bootstrap não paramétrico "
            "com 1.000 reamostras e semente fixa (resultados reprodutíveis)."
        )
    )

bench = custom_bench if bench_label == "Personalizado" else bench_options[bench_label]

with st.expander("💡 Black-Litterman: Convicções e Nível de Confiança"):
    st.caption(
        "⚠️ **Premissa de mandato:** as views representam convicções declaradas ex-ante, "
        "equivalentes a um IPS (Investment Policy Statement). O walk-forward as mantém "
        "constantes em todo o período simulado. Views em retorno absoluto (total) anualizado; "
        "valor zero significa ausência de view."
    )
    views, confs = {}, {}
    if tickers:
        v_cols = st.columns(min(len(tickers), 5))
        for i, t in enumerate(tickers):
            with v_cols[i % len(v_cols)]:
                v = st.number_input(
                    f"E[R] {t} (%)", -50, 100, 0, key=f"v_{t}",
                    help=(
                        f"Retorno absoluto anualizado esperado para {t}. "
                        "Zero = sem view (o ativo segue o prior de equilíbrio)."
                    )
                )
                c = st.slider(
                    f"Confiança {t}", 0.1, 1.0, 0.5, key=f"c_{t}",
                    help=(
                        "Controla Ω_ii = (P_i τΣ P_i') / confiança. "
                        "1,0 = view domina o prior; 0,1 = prior domina a view."
                    )
                )
                if v != 0:
                    views[t], confs[t] = v / 100, c

# ==============================================================================
# 🚀 EXECUÇÃO PRINCIPAL
# ==============================================================================

if st.button("🚀 GERAR RELATÓRIO QUANTITATIVO COMPLETO"):

    if len(tickers) < 2:
        st.error("Informe ao menos 2 ativos.")
        st.stop()
    if len(tickers) > MAX_ASSETS:
        st.error(f"O universo tem {len(tickers)} ativos; o limite do terminal é {MAX_ASSETS}.")
        st.stop()

    with st.spinner("Processando Walk-Forward e Estimadores Robustos..."):

        # --- Download e validação de dados ---
        all_tickers = tickers + ([bench] if bench not in tickers else [])
        raw = Ticker(all_tickers).history(start=s_date.isoformat())

        # v8.1: o yahooquery devolve dict (e não DataFrame) quando nenhum ticker é válido
        if not isinstance(raw, pd.DataFrame) or raw.empty:
            st.error("Nenhum dado retornado pelo Yahoo Finance. Verifique os tickers.")
            st.stop()

        df_raw = raw.reset_index()
        df_raw['date'] = df_raw['date'].map(to_local_day)
        prices_nan = df_raw.pivot_table(
            index='date', columns='symbol', values='adjclose', aggfunc='last'
        ).sort_index()
        prices_nan = prices_nan[prices_nan.index >= pd.Timestamp(s_date)]
        prices_raw = prices_nan.ffill()  # Propaga último preço válido (feriados e calendários distintos)

        # v8.1: tickers sem nenhum dado
        not_found = [t for t in tickers if t not in prices_raw.columns or prices_raw[t].isna().all()]
        if not_found:
            st.warning(f"⚠️ Sem dados no Yahoo Finance (excluídos da análise): **{', '.join(not_found)}**")

        # v8.1: diagnóstico de cobertura calculado ANTES do ffill, em duas dimensões:
        # (a) início tardio — trunca a amostra comum; (b) lacunas internas.
        data_warnings = []
        first_dates = {}
        for t in [x for x in all_tickers if x in prices_nan.columns]:
            s = prices_nan[t]
            fv = s.first_valid_index()
            if fv is None:
                continue
            first_dates[t] = fv
            gap_pct = s.loc[fv:].isna().mean() * 100
            if gap_pct > 10:
                data_warnings.append(
                    f"**{t}**: {gap_pct:.1f}% de lacunas internas após o primeiro registro "
                    f"({str(fv)[:10]}). Parte é esperada com calendários distintos (BR/EUA)."
                )
        if data_warnings:
            st.warning(
                "⚠️ **Cobertura de dados incompleta:**\n\n" + "\n\n".join(data_warnings) +
                "\n\nLacunas preenchidas por ffill geram retornos nulos artificiais e "
                "subestimam volatilidade e correlações."
            )

        prices_full = prices_raw.dropna(subset=[c for c in all_tickers if c in prices_raw.columns
                                                and c not in not_found])

        # v8.1: cobertura contra DIAS ÚTEIS do período (a v8.0 usava dias corridos,
        # e a razão ficava em ~0,69 mesmo com dados completos, disparando o aviso sempre)
        requested_bdays = max(np.busday_count(s_date, date.today()), 1)
        coverage_ratio = len(prices_full) / requested_bdays
        limiting = max(first_dates, key=first_dates.get) if first_dates else None

        if coverage_ratio < 0.50:
            st.error(
                f"❌ A amostra comum ({len(prices_full)} pregões) cobre menos de 50% do período "
                f"solicitado. Ativo que define o início: **{limiting}** "
                f"({str(first_dates.get(limiting))[:10]}). Substitua-o ou reduza o período."
            )
            st.stop()
        elif coverage_ratio < 0.85:
            st.warning(
                f"⚠️ A amostra comum ({len(prices_full)} pregões) cobre {coverage_ratio:.0%} do "
                f"período solicitado. Ativo que define o início: **{limiting}** "
                f"({str(first_dates.get(limiting))[:10]})."
            )

        if bench not in prices_full.columns or bench in not_found:
            st.error(f"Benchmark '{bench}' não encontrado no Yahoo Finance. Verifique o ticker.")
            st.stop()

        bench_prices = prices_full[bench]
        asset_cols = [t for t in tickers if t in prices_full.columns and t not in not_found]
        asset_prices = prices_full[asset_cols]
        n = len(asset_cols)

        if n < 2:
            st.error("Menos de 2 ativos com dados válidos.")
            st.stop()

        cap = max_w_pct / 100
        if cap * n < 1:
            cap = np.ceil(100 / n) / 100
            st.warning(
                f"⚠️ Peso máximo de {max_w_pct}% é inviável para {n} ativos "
                f"(exige ≥ 1/N). Ajustado para {cap:.0%}."
            )

        bench_rets = bench_prices.pct_change().dropna()
        rets = asset_prices.pct_change().dropna()

        if len(rets) < 252 + 21:
            st.error(
                f"Amostra comum de {len(rets)} pregões é insuficiente para o walk-forward "
                "(mínimo de 273: 252 de treino + 21 de teste)."
            )
            st.stop()

        # --- Estimadores robustos (estáticos, ex-ante) ---
        cov_robust = LedoitWolf().fit(rets).covariance_ * 252
        prior = equilibrium_prior(cov_robust, rets, rf_rate)
        mu_bl, _ = black_litterman_full(prior, cov_robust, views, confs)

        # --- Otimizações estáticas ---
        opt_s, conv_s = safe_optimize(
            lambda w: -calculate_stats(w, mu_bl.values, cov_robust, rf_rate)[2], n, cap)
        opt_v, conv_v = safe_optimize(
            lambda w: calculate_stats(w, mu_bl.values, cov_robust, rf_rate)[1], n, cap)
        opt_rp, conv_rp = safe_optimize(
            lambda w: risk_parity_objective(w, cov_robust), n, cap)

        failed = [k for k, v in {"Máximo Sharpe": conv_s, "Mínima Variância": conv_v,
                                 "Paridade de Risco": conv_rp}.items() if not v]
        if failed:
            st.warning(
                f"⚠️ Otimização não convergiu para: **{', '.join(failed)}**. Pesos exibidos são "
                "a melhor aproximação via reinicialização múltipla. Interprete com cautela."
            )

        # --- Walk-Forward Backtest (out-of-sample) ---
        rolling, wf_diag = rolling_backtest(rets, rf_rate, t_cost, views, confs, cap)
        bench_aligned = bench_rets.reindex(rolling.index).fillna(0)

        if wf_diag['falhas'] > 0:
            st.info(
                f"ℹ️ {wf_diag['falhas']} de {wf_diag['janelas']} janelas de rebalanceamento não "
                "convergiram. Nesses períodos, a carteira foi mantida sem alteração (hold strategy)."
            )

        # ==============================================================================
        # 📊 OUTPUT 1: PERFORMANCE OUT-OF-SAMPLE (REALIZADA)
        # ==============================================================================
        st.markdown("<div class='secao-titulo'>3. PERFORMANCE OUT-OF-SAMPLE (REALIZADA)</div>",
                    unsafe_allow_html=True)

        ann_ret = rolling.mean() * 252
        ann_vol = rolling.std() * np.sqrt(252)
        sharpe = (ann_ret - rf_rate) / ann_vol
        tracking_error = np.std(rolling - bench_aligned) * np.sqrt(252)
        info_ratio = (ann_ret - bench_aligned.mean() * 252) / (tracking_error + 1e-9)
        cum = (1 + rolling).cumprod()
        max_dd = ((cum / cum.cummax()) - 1).min()
        calmar = ann_ret / abs(max_dd) if abs(max_dd) > 0 else np.nan

        if run_bootstrap:
            with st.spinner("Calculando intervalos de confiança via bootstrap (1.000 reamostras)..."):
                sharpe_mean, sharpe_lo, sharpe_hi = bootstrap_sharpe_ci(rolling.values, rf_rate)
                mdd_mean, mdd_lo, mdd_hi = bootstrap_maxdd_ci(rolling.values)

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric(
            "Retorno Anualizado", f"{ann_ret:.2%}",
            help="Retorno médio diário × 252, líquido dos custos de transação deduzidos a cada rebalanceamento."
        )
        c2.metric(
            "Sharpe Ratio", f"{sharpe:.2f}",
            delta=f"IC 95%: [{sharpe_lo:.2f}, {sharpe_hi:.2f}]" if run_bootstrap else None,
            delta_color="off",
            help="(Rp − rf) / σp realizado. O IC bootstrap indica a incerteza estatística do estimador."
        )
        c3.metric(
            "Information Ratio", f"{info_ratio:.2f}",
            help=f"Excesso de retorno anualizado sobre o benchmark ({bench}) / Tracking Error."
        )
        c4.metric(
            "Max Drawdown", f"{max_dd:.2%}",
            delta=f"IC 95%: [{mdd_lo:.2%}, {mdd_hi:.2%}]" if run_bootstrap else None,
            delta_color="off",
            help="Maior queda entre pico e vale. O IC bootstrap tende a subestimar o risco sequencial."
        )
        c5.metric(
            "Calmar Ratio", f"{calmar:.2f}" if not np.isnan(calmar) else "N/A",
            help="Retorno anualizado / |Max Drawdown|."
        )

        cap_txt = f"Peso máximo por ativo: {cap:.0%}. "
        to_txt = (f"Turnover médio por rebalanceamento: {wf_diag['turnover_medio']:.1%}. "
                  if not np.isnan(wf_diag['turnover_medio']) else "")
        boot_txt = (f"ICs (95%) via bootstrap não paramétrico com 1.000 reamostras sobre "
                    f"{len(rolling)} observações diárias. " if run_bootstrap else "")
        st.caption(f"📊 *{boot_txt}{to_txt}{cap_txt}"
                   f"{wf_diag['janelas']} janelas de teste de ~21 pregões.*")

        fig_bt = go.Figure()
        fig_bt.add_trace(go.Scatter(
            x=rolling.index, y=cum * 10000,
            name="Estratégia (Walk-Forward)", line=dict(color='#1e3a8a', width=3)
        ))
        fig_bt.add_trace(go.Scatter(
            x=bench_aligned.index, y=(1 + bench_aligned).cumprod() * 10000,
            name=f"Benchmark ({bench})", line=dict(color='gray', dash='dot')
        ))
        fig_bt.update_layout(
            title="Equity Curve: Walk-Forward Validation (10.000 inicial)",
            template="plotly_white", height=500,
            legend=dict(orientation="h", y=-0.2, xanchor="center", x=0.5),
            yaxis_title="Valor", xaxis_title="Data"
        )
        st.plotly_chart(fig_bt, width='stretch', key="equity_curve")

        dd_series = (cum / cum.cummax()) - 1
        fig_dd = go.Figure()
        fig_dd.add_trace(go.Scatter(
            x=dd_series.index, y=dd_series * 100,
            fill='tozeroy', fillcolor='rgba(220,50,50,0.15)',
            line=dict(color='rgba(220,50,50,0.8)', width=1), name="Drawdown (%)"
        ))
        fig_dd.update_layout(
            title="Underwater Chart (Drawdown %)", template="plotly_white", height=280,
            yaxis_title="Drawdown (%)", xaxis_title="Data", margin=dict(t=40, b=40)
        )
        st.plotly_chart(fig_dd, width='stretch', key="underwater")

        # ==============================================================================
        # 📊 OUTPUT 2: ALOCAÇÃO E FRONTEIRA EFICIENTE
        # ==============================================================================
        st.markdown("<div class='secao-titulo'>4. ANÁLISE DE ALOCAÇÃO E FRONTEIRA EFICIENTE</div>",
                    unsafe_allow_html=True)

        tabs = st.tabs(["🎯 Máximo Sharpe", "🛡️ Mínima Variância", "⚖️ Paridade de Risco"])
        mandatos = [
            "Portfólio de tangência: maximiza a inclinação da Capital Allocation Line (CAL).",
            "Carteira defensiva: minimiza a variância total (Σ Ledoit-Wolf). Ignora retornos "
            "esperados — adequada quando há baixa confiança em μ_BL.",
            "Risk budgeting: equaliza as contribuições de risco. Se o teto de concentração "
            "estiver ativo para algum ativo, a paridade é aproximada (ver coluna de contribuição).",
        ]

        for i, (tab, opt, guia) in enumerate(zip(tabs, [opt_s, opt_v, opt_rp], mandatos)):
            with tab:
                w = opt.x
                r, v, s = calculate_stats(w, mu_bl.values, cov_robust, rf_rate)
                rc = risk_contributions(w, cov_robust)
                st.write(f"**Mandato:** {guia}")

                col_a, col_b = st.columns(2)
                with col_a:
                    st.write("**Pesos de Alocação e Contribuição de Risco**")
                    df_pesos = pd.DataFrame({
                        'Peso (%)': (w * 100).round(2),
                        'Contrib. Risco (%)': (rc * 100).round(2),
                        'μ BL (%)': (mu_bl.values * 100).round(2),
                    }, index=asset_cols)
                    st.dataframe(
                        df_pesos.style.format("{:.2f}")
                        .background_gradient(subset=['Peso (%)'], cmap='Blues')
                        .background_gradient(subset=['Contrib. Risco (%)'], cmap='Oranges'),
                        width='stretch', height=min(38 * (n + 1), 800)
                    )
                with col_b:
                    fig_rc = go.Figure(go.Bar(
                        x=asset_cols, y=(rc * 100).tolist(),
                        marker_color='#3b82f6', name='Contrib. Risco (%)'
                    ))
                    fig_rc.add_trace(go.Bar(
                        x=asset_cols, y=(w * 100).tolist(),
                        marker_color='rgba(30,58,138,0.4)', name='Peso Nominal (%)'
                    ))
                    fig_rc.update_layout(
                        title="Peso Nominal vs Contribuição de Risco",
                        barmode='group', template="plotly_white", height=360,
                        legend=dict(orientation="h", y=-0.3),
                        yaxis_title="%", margin=dict(t=40, b=80),
                        xaxis=dict(tickangle=-45 if n > 8 else 0)
                    )
                    st.plotly_chart(fig_rc, width='stretch', key=f"allocation_chart_{i}")

                n_eff = 1 / np.sum(w ** 2)
                n_pos = int((w > 0.005).sum())
                st.info(
                    f"📐 **Estatísticas ex-ante (Black-Litterman):** "
                    f"Retorno Esperado: {r:.2%} | Volatilidade: {v:.2%} | Sharpe: {s:.2f} | "
                    f"Ativos com peso > 0,5%: {n_pos} de {n} | Nº efetivo (1/Σw²): {n_eff:.1f}"
                )

        col_g1, col_g2 = st.columns(2)

        with col_g1:
            st.write("**Fronteira Eficiente Paramétrica (Markowitz Robusto)**")

            r_s, v_s, _ = calculate_stats(opt_s.x, mu_bl.values, cov_robust, rf_rate)
            r_v, v_v, _ = calculate_stats(opt_v.x, mu_bl.values, cov_robust, rf_rate)
            r_rp, v_rp, _ = calculate_stats(opt_rp.x, mu_bl.values, cov_robust, rf_rate)

            with st.spinner("Calculando fronteira eficiente paramétrica..."):
                front_vols, front_rets = efficient_frontier_parametric(
                    mu_bl.values, cov_robust, cap, r_start=r_v, n_points=150
                )

            # v8.1: nuvem via Dirichlet(α=0,2) projetada no teto de concentração.
            # Pesos uniformes normalizados convergem para 1/N quando N cresce e
            # comprimiam a nuvem; a projeção evita pontos acima da fronteira restrita.
            rng_mc = np.random.default_rng(SEED)
            W = rng_mc.dirichlet(np.full(n, 0.2), 2000)
            W = np.array([project_capped_simplex(w_i, cap) for w_i in W])
            mc_r = W @ mu_bl.values
            mc_v = np.sqrt(np.einsum('ij,jk,ik->i', W, cov_robust, W))
            mc_s = (mc_r - rf_rate) / mc_v

            fig_fe = go.Figure()
            fig_fe.add_trace(go.Scatter(
                x=mc_v * 100, y=mc_r * 100, mode='markers',
                marker=dict(color=mc_s, colorscale='Viridis', size=3, opacity=0.4,
                            showscale=True, colorbar=dict(title="Sharpe", x=1.15)),
                name="Amostragem Monte Carlo"
            ))
            if len(front_vols) > 5:
                fig_fe.add_trace(go.Scatter(
                    x=front_vols * 100, y=front_rets * 100, mode='lines',
                    line=dict(color='black', width=2.5), name="Fronteira Eficiente (paramétrica)"
                ))
            for (vv, rr, lbl, col, sym) in [
                (v_s, r_s, "Max Sharpe", 'red', 'star'),
                (v_v, r_v, "Min Vol", 'blue', 'diamond'),
                (v_rp, r_rp, "Risk Parity", 'green', 'triangle-up'),
            ]:
                fig_fe.add_trace(go.Scatter(
                    x=[vv * 100], y=[rr * 100], mode='markers+text',
                    marker=dict(color=col, size=14, symbol=sym),
                    text=[lbl], textposition="top right", name=lbl
                ))
            fig_fe.update_layout(
                xaxis_title="Risco Anualizado (%)", yaxis_title="Retorno Esperado BL (%)",
                template="plotly_white", margin=dict(r=150), height=500,
                legend=dict(orientation="h", y=-0.25, xanchor="center", x=0.5)
            )
            st.plotly_chart(fig_fe, width='stretch', key="frontier")
            st.caption(
                "**Linha preta:** ramo eficiente, da carteira de mínima variância ao maior retorno "
                f"atingível com teto de {cap:.0%} por ativo. Cada ponto é o portfólio de mínima "
                "volatilidade para aquele retorno-alvo."
            )

        with col_g2:
            # v8.1: correlação derivada da própria Σ Ledoit-Wolf (a v8.0 exibia a correlação
            # amostral sob o título "robusta")
            d = np.sqrt(np.diag(cov_robust))
            corr_matrix = pd.DataFrame(cov_robust / np.outer(d, d), index=asset_cols, columns=asset_cols)
            st.write("**Matriz de Correlação Robusta (Ledoit-Wolf)**")

            show_text = n <= 12   # v8.1: acima de 12 ativos os rótulos ficam ilegíveis
            fig_heatmap = go.Figure(go.Heatmap(
                z=corr_matrix.values, x=asset_cols, y=asset_cols,
                colorscale='RdBu', zmin=-1, zmax=1, zmid=0,
                text=corr_matrix.round(2).values if show_text else None,
                texttemplate="%{text}" if show_text else None,
                textfont=dict(size=11),
                hovertemplate="%{y} × %{x}: %{z:.2f}<extra></extra>",
                colorbar=dict(title="Correlação", thickness=15)
            ))
            fig_heatmap.update_layout(
                template="plotly_white", height=500,
                margin=dict(t=20, b=20, l=20, r=80), xaxis=dict(tickangle=-45)
            )
            st.plotly_chart(fig_heatmap, width='stretch', key="corr_heatmap")
            st.caption(
                f"Correlações implícitas na Σ com encolhimento Ledoit-Wolf."
                + ("" if show_text else " Valores por célula disponíveis ao passar o cursor.")
            )

        # ==============================================================================
        # 📊 OUTPUT 3: DISTRIBUIÇÃO E ESTATÍSTICAS COMPARATIVAS
        # ==============================================================================
        st.markdown("<div class='secao-titulo'>5. ANÁLISE DE DISTRIBUIÇÃO E RISCO</div>",
                    unsafe_allow_html=True)

        monthly_rets = rolling.resample('ME').apply(lambda x: (1 + x).prod() - 1)
        bench_monthly = bench_aligned.resample('ME').apply(lambda x: (1 + x).prod() - 1)

        col_r1, col_r2 = st.columns(2)
        with col_r1:
            fig_dist = go.Figure()
            fig_dist.add_trace(go.Histogram(
                x=monthly_rets * 100, name="Estratégia",
                nbinsx=30, marker_color='rgba(30,58,138,0.7)', opacity=0.75
            ))
            fig_dist.add_trace(go.Histogram(
                x=bench_monthly * 100, name="Benchmark",
                nbinsx=30, marker_color='rgba(128,128,128,0.5)', opacity=0.75
            ))
            fig_dist.update_layout(
                barmode='overlay', title="Distribuição de Retornos Mensais",
                xaxis_title="Retorno Mensal (%)", yaxis_title="Frequência",
                template="plotly_white", height=350, legend=dict(orientation="h", y=-0.25)
            )
            st.plotly_chart(fig_dist, width='stretch', key="dist_hist")

        with col_r2:
            def describe_rets(r):
                ann_r = r.mean() * 252
                ann_v = r.std() * np.sqrt(252)
                cum_r = (1 + r).cumprod()
                mdd = ((cum_r / cum_r.cummax()) - 1).min()
                return {
                    'Retorno Anual (%)':  f"{ann_r:.2%}",
                    'Volatilidade (%)':   f"{ann_v:.2%}",
                    'Sharpe':             f"{(ann_r - rf_rate) / ann_v:.2f}",
                    'Calmar':             f"{ann_r / abs(mdd):.2f}" if abs(mdd) > 0 else "N/A",
                    'Max Drawdown':       f"{mdd:.2%}",
                    'VaR 95% (diário)':   f"{r.quantile(0.05):.2%}",
                    'Skewness':           f"{float(r.skew()):.3f}",
                    'Kurtosis (excesso)': f"{float(r.kurtosis()):.3f}",
                }

            df_stats = pd.DataFrame({
                "Estratégia": describe_rets(rolling),
                "Benchmark":  describe_rets(bench_aligned),
            })
            st.write("**Estatísticas Comparativas**")
            st.dataframe(df_stats, width='stretch', height=320)

        # ==============================================================================
        # 📊 OUTPUT 4: CALENDÁRIO DE RETORNOS MENSAIS (HEATMAP)
        # ==============================================================================
        st.markdown("<div class='secao-titulo'>6. CALENDÁRIO DE RETORNOS MENSAIS</div>",
                    unsafe_allow_html=True)

        # v8.1: colunas indexadas pelo número do mês. Na v8.0 os rótulos eram fatiados
        # por posição e ficavam deslocados quando algum mês não aparecia na amostra.
        month_names = ['Jan', 'Fev', 'Mar', 'Abr', 'Mai', 'Jun',
                       'Jul', 'Ago', 'Set', 'Out', 'Nov', 'Dez']
        pivot_df = pd.DataFrame({
            'year':  monthly_rets.index.year,
            'month': monthly_rets.index.month,
            'ret':   monthly_rets.values
        }).pivot(index='year', columns='month', values='ret').reindex(columns=range(1, 13))
        pivot_df.columns = month_names

        fig_cal = go.Figure(go.Heatmap(
            z=pivot_df.values * 100,
            x=month_names, y=pivot_df.index.astype(str).tolist(),
            colorscale='RdYlGn', zmid=0,
            text=(pivot_df * 100).round(1).values,
            texttemplate="%{text}%", textfont=dict(size=10),
            colorbar=dict(title="Retorno (%)", thickness=15)
        ))
        fig_cal.update_layout(
            template="plotly_white", height=max(200, len(pivot_df) * 50 + 80),
            margin=dict(t=20, b=20), yaxis=dict(autorange='reversed', type='category')
        )
        st.plotly_chart(fig_cal, width='stretch', key="calendar")

    st.success("✅ Relatório gerado com sucesso.")

# ==============================================================================
# 🗂️ SIDEBAR: CRÉDITOS E DISCLAIMER
# ==============================================================================
st.sidebar.markdown("---")
st.sidebar.markdown("© 2026 Rafael Grilli — Grilli Research")
st.sidebar.markdown(
    "**Disclaimer:** Este terminal é uma ferramenta de análise quantitativa. "
    "Não constitui recomendação de investimento. "
    "Resultados históricos não garantem performance futura. "
    "Toda decisão de alocação deve considerar o perfil de risco, "
    "horizonte e objetivos específicos do investidor."
)
