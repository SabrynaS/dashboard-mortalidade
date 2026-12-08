"""
Painel: Mortalidade e Indicadores Socioeconômicos nos Municípios Brasileiros (SIM 2024)
Projeto CRISP-DM — Fase 6 (Implantação) — Sabryna Rodrigues Araújo (UFMA)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Mortalidade e Indicadores Socioeconômicos", page_icon="🗺️", layout="wide")

DATA = Path(__file__).parent / "data"

# ------------------------------------------------------------------ cores (paleta validada)
AZUL, LARANJA, VERDEAGUA, AMARELO, VERMELHO = "#257de0", "#f47230", "#00b894", "#f2a600", "#ec4647"
TXT, TXT2, GRADE, EIXO = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIV = [[0.0, "#0e3d7e"], [0.2, "#2370cd"], [0.4, "#9dc8f7"], [0.5, "#efefef"],
       [0.6, "#f6b3b3"], [0.8, "#ec4647"], [1.0, "#9e2324"]]
PERFIL_COR = {
    "Alta vulnerabilidade e mortalidade acima do esperado": VERMELHO,
    "Alta vulnerabilidade e mortalidade abaixo do esperado": AMARELO,
    "Baixa vulnerabilidade e mortalidade acima do esperado": VERDEAGUA,
    "Baixa vulnerabilidade e mortalidade abaixo do esperado": AZUL,
}
PERFIL_CURTO = {
    "Alta vulnerabilidade e mortalidade acima do esperado": "Prioritário: alta vulnerabilidade, mortalidade acima do esperado",
    "Alta vulnerabilidade e mortalidade abaixo do esperado": "Alta vulnerabilidade, mortalidade abaixo do esperado (atenção ao registro)",
    "Baixa vulnerabilidade e mortalidade acima do esperado": "Baixa vulnerabilidade, mortalidade acima do esperado",
    "Baixa vulnerabilidade e mortalidade abaixo do esperado": "Baixa vulnerabilidade, mortalidade abaixo do esperado",
}

CAPITULOS = {
    "I": "Infecciosas e parasitárias", "II": "Neoplasias (câncer)", "III": "Sangue e imunidade",
    "IV": "Endócrinas e metabólicas", "V": "Transtornos mentais", "VI": "Sistema nervoso",
    "VII": "Olho", "VIII": "Ouvido", "IX": "Aparelho circulatório", "X": "Aparelho respiratório",
    "XI": "Aparelho digestivo", "XII": "Pele", "XIII": "Osteomuscular", "XIV": "Geniturinário",
    "XV": "Gravidez e parto", "XVI": "Perinatais", "XVII": "Malformações congênitas",
    "XVIII": "Mal definidas", "XIX": "Lesões e envenenamentos", "XX": "Causas externas", "XXI": "Contatos com serviços de saúde", "XXII": "Propósitos especiais (COVID-19)",
}


def fmt(v, d=1, pct=False):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    s = f"{v:,.{d}f}".replace(",", "#").replace(".", ",").replace("#", ".")
    return s + ("%" if pct else "")


def layout(fig, h=420, legenda=True):
    fig.update_layout(
        height=h, margin=dict(l=10, r=10, t=30, b=10), paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif", color=TXT, size=13),
        showlegend=legenda, hoverlabel=dict(bgcolor="white", font_size=13),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
        separators=",.",
    )
    fig.update_xaxes(gridcolor=GRADE, linecolor=EIXO, zeroline=False, tickfont_color=TXT2, title_font_color=TXT2)
    fig.update_yaxes(gridcolor=GRADE, linecolor=EIXO, zeroline=False, tickfont_color=TXT2, title_font_color=TXT2)
    return fig


# ------------------------------------------------------------------ dados
@st.cache_data
def carregar():
    base = pd.read_csv(DATA / "base_analitica_municipal.csv", dtype={"cod7": str, "cod6": str})
    res = pd.read_csv(DATA / "resultados_modelagem_municipal.csv", dtype={"cod7": str})
    cols = ["cod7", "rmp_prevista", "razao_obs_prev", "residuo_pearson", "indice_vulnerabilidade", "perfil"]
    df = base.merge(res[cols], on="cod7", how="left")
    df["rotulo"] = df.municipio + " (" + df.uf + ")"
    df["uf_cod"] = df.cod7.str[:2]
    return df


@st.cache_data
def malha(nome):
    with open(DATA / nome, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def tabela(nome, **kw):
    p = DATA / nome
    return pd.read_csv(p, **kw) if p.exists() else None


DF = carregar()
UFS = sorted(DF.uf.dropna().unique())
REGIOES = ["Norte", "Nordeste", "Sudeste", "Sul", "Centro-Oeste"]

INDICADORES = {
    "Mortalidade ajustada por idade (RMP suavizada)": dict(col="rmp_eb", tipo="div", centro=1.0, d=2,
        desc="Razão entre óbitos observados e esperados para a idade da população, suavizada para municípios pequenos. 1 = o esperado; acima de 1 = mais óbitos que o esperado."),
    "Taxa padronizada por idade (por 100 mil hab.)": dict(col="tx_padronizada", tipo="seq", d=1,
        desc="Óbitos por 100 mil habitantes se todos os municípios tivessem a estrutura etária do Brasil. Instável em municípios muito pequenos."),
    "Taxa bruta suavizada (por 100 mil hab.)": dict(col="tx_bruta_eb", tipo="seq", d=1,
        desc="Óbitos por 100 mil habitantes, sem ajuste por idade, suavizada para municípios pequenos."),
    "Taxa de homicídios suavizada (por 100 mil hab.)": dict(col="tx_homicidio_eb", tipo="seq", d=1,
        desc="Homicídios (CID-10 X85–Y09) por 100 mil habitantes, suavizada para municípios pequenos."),
    "Acima ou abaixo do previsto pelo modelo (observado ÷ previsto)": dict(col="razao_obs_prev", tipo="div", centro=1.0, d=2,
        desc="Compara os óbitos observados com os previstos pela regressão binomial negativa para as condições socioeconômicas do município. Acima de 1 = morre mais do que suas condições explicam."),
    "Perfil do município (k-means)": dict(col="perfil", tipo="cat",
        desc="Grupos que combinam vulnerabilidade socioeconômica e mortalidade ajustada por idade."),
    "Índice de vulnerabilidade socioeconômica": dict(col="indice_vulnerabilidade", tipo="seq", d=2,
        desc="Resumo (PCA) de renda, alfabetização, esgoto, água, lixo e urbanização. Valores altos = mais vulnerável."),
    "Causas mal definidas (% dos óbitos)": dict(col="pct_mal_def", tipo="seq", d=1, pct=True,
        desc="Proporção de óbitos com causa mal definida (CID-10 R00–R99): indicador da qualidade do registro."),
    "Renda domiciliar per capita (R$)": dict(col="renda_pc", tipo="seq", d=0, desc="Censo 2022."),
    "Alfabetização, 15 anos ou mais (%)": dict(col="pct_alfabetizacao", tipo="seq", d=1, pct=True, desc="Censo 2022."),
    "Esgotamento adequado (% dos domicílios)": dict(col="pct_esgoto_adequado", tipo="seq", d=1, pct=True, desc="Censo 2022."),
    "Água da rede geral (% dos domicílios)": dict(col="pct_agua_rede", tipo="seq", d=1, pct=True, desc="Censo 2022."),
    "Lixo coletado (% dos domicílios)": dict(col="pct_lixo_coletado", tipo="seq", d=1, pct=True, desc="Censo 2022."),
    "População urbana (%)": dict(col="pct_urbana", tipo="seq", d=1, pct=True, desc="Censo 2022."),
    "PIB per capita (R$)": dict(col="pib_pc", tipo="seq", d=0, desc="PIB municipal 2023 ÷ população 2024."),
}


def filtrar(df, regiao, uf):
    if uf != "Todas":
        return df[df.uf == uf]
    if regiao != "Todas":
        return df[df.regiao == regiao]
    return df


def mapa(dados, ind, chave="mapa", altura=560, nivel="Município"):
    cfg = INDICADORES[ind]; col = cfg["col"]
    d = dados.dropna(subset=[col]).copy()
    if nivel == "UF":
        geo, ids, nomes = malha("malha_ufs.geojson"), "uf_cod", "uf"
    else:
        geo, ids, nomes = malha("malha_municipios.geojson"), "cod7", "rotulo"
    hover = {"pop2024": ":,.0f", "obitos": ":,.0f", col: (True if cfg["tipo"] == "cat" else f":.{cfg.get('d', 1)}f"),
             ids: False}
    kw = dict(geojson=geo, locations=ids, featureidkey="properties.id", color=col, hover_name=nomes,
              hover_data=hover, labels={col: ind.split(" (")[0], "pop2024": "População 2024", "obitos": "Óbitos 2024"},
              map_style="white-bg", opacity=0.9)
    if cfg["tipo"] == "cat":
        fig = px.choropleth_map(d, color_discrete_map=PERFIL_COR,
                                category_orders={col: list(PERFIL_COR)}, **kw)
    elif cfg["tipo"] == "div":
        lim = max(abs(d[col].quantile(0.02) - 1), abs(d[col].quantile(0.98) - 1))
        fig = px.choropleth_map(d, color_continuous_scale=DIV, range_color=(1 - lim, 1 + lim), **kw)
    else:
        lo, hi = d[col].quantile(0.02), d[col].quantile(0.98)
        fig = px.choropleth_map(d, color_continuous_scale=SEQ, range_color=(lo, hi), **kw)
    lat, lon, zoom = -14.0, -53.5, 3.15
    fig.update_traces(marker_line_width=0.2, marker_line_color="white")
    if len(d) and d.uf.nunique() < 27:
        # enquadra a área filtrada
        feats = [f for f in geo["features"] if f["properties"]["id"] in set(d[ids])]
        xs, ys = [], []
        for f in feats:
            def walk(c):
                if isinstance(c[0], (int, float)):
                    xs.append(c[0]); ys.append(c[1])
                else:
                    for k in c: walk(k)
            walk(f["geometry"]["coordinates"])
        if xs:
            lon, lat = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            span = max(max(xs) - min(xs), (max(ys) - min(ys)) * 1.3)
            zoom = float(np.clip(np.log2(360 / max(span, 0.5)) - 0.9, 2.5, 8))
    fig.update_layout(map=dict(center=dict(lat=lat, lon=lon), zoom=zoom, layers=[dict(
        sourcetype="geojson", source=malha("malha_ufs.geojson"), type="line", color="#666666", line=dict(width=0.8))]))
    layout(fig, altura, legenda=cfg["tipo"] == "cat")
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0),
                      coloraxis_colorbar=dict(title=None, thickness=12, len=0.6, tickfont_color=TXT2),
                      legend=dict(orientation="v", y=0.02, yanchor="bottom", x=0.01, bgcolor="rgba(255,255,255,0.85)"))
    ev = st.plotly_chart(fig, width="stretch", key=chave, on_select="rerun", selection_mode="points",
                         config={"scrollZoom": True, "displaylogo": False})
    try:
        pts = ev.selection.points
        if pts:
            loc = pts[0].get("location")
            if nivel == "Município" and loc:
                return loc
    except Exception:
        pass
    return None


def cartao_municipio(cod7):
    r = DF[DF.cod7 == cod7]
    if r.empty:
        return
    r = r.iloc[0]
    st.markdown(f"#### {r.rotulo}")
    c = st.columns(4)
    c[0].metric("População 2024", fmt(r.pop2024, 0))
    c[1].metric("Óbitos 2024", fmt(r.obitos, 0))
    c[2].metric("RMP suavizada", fmt(r.rmp_eb, 2), help="1 = mortalidade esperada para a idade da população")
    c[3].metric("Homicídios / 100 mil (suav.)", fmt(r.tx_homicidio_eb, 1))
    if isinstance(r.perfil, str):
        st.caption(f"Perfil: **{PERFIL_CURTO[r.perfil]}** · Veja todos os detalhes na página *Ficha do município*.")


# ------------------------------------------------------------------ navegação
st.sidebar.title("Mortalidade × condições socioeconômicas")
st.sidebar.caption("Municípios brasileiros · óbitos de 2024 (SIM/DATASUS) · indicadores do IBGE e do Censo 2022")
PAGINAS = ["Mapa da mortalidade", "Causas de morte", "Indicadores e modelo", "Municípios prioritários",
           "Ficha do município", "Sobre os dados"]
pagina = st.sidebar.radio("Página", PAGINAS, label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.caption("Projeto CRISP-DM · Ciência de Dados (UFMA) · Sabryna Rodrigues Araújo")

# ================================================================== 1. MAPA
if pagina == "Mapa da mortalidade":
    st.title("Mapa da mortalidade nos municípios")
    tot_ob, tot_pop = DF.obitos.sum(), DF.pop2024.sum()
    k = st.columns(4)
    k[0].metric("Óbitos em 2024", fmt(tot_ob, 0), help="Óbitos com município de residência conhecido (SIM 2024)")
    k[1].metric("Taxa bruta (por 100 mil)", fmt(tot_ob / tot_pop * 1e5, 1))
    k[2].metric("Homicídios em 2024", fmt(DF.obitos_homicidio.sum(), 0))
    k[3].metric("Municípios com RMP > 1", fmt((DF.rmp_eb > 1).sum(), 0), help="Municípios com mortalidade acima do esperado para a idade da população (RMP suavizada)")

    f = st.columns([3, 1.2, 1.2, 1])
    ind = f[0].selectbox("Indicador", list(INDICADORES), index=0)
    regiao = f[1].selectbox("Região", ["Todas"] + REGIOES)
    ufs = UFS if regiao == "Todas" else sorted(DF[DF.regiao == regiao].uf.unique())
    uf = f[2].selectbox("UF", ["Todas"] + ufs)
    nivel = f[3].radio("Nível", ["Município", "UF"], horizontal=True,
                       disabled=INDICADORES[ind]["tipo"] == "cat")
    st.caption(INDICADORES[ind]["desc"])
    dados = filtrar(DF, regiao, uf)
    if nivel == "UF" and INDICADORES[ind]["tipo"] != "cat":
        col = INDICADORES[ind]["col"]
        d2 = dados.assign(obs_idade=dados.obitos - dados.obitos_idade_ign,
                          _w=dados.pop2024.where(dados[col].notna(), 0).fillna(0),
                          _v=(dados[col] * dados.pop2024).where(dados[col].notna(), 0).fillna(0))
        agg = d2.groupby(["uf", "uf_cod"], as_index=False).agg(
            pop2024=("pop2024", "sum"), obitos=("obitos", "sum"), hom=("obitos_homicidio", "sum"),
            obs=("obs_idade", "sum"), esp=("obitos_esperados", "sum"), w=("_w", "sum"), v=("_v", "sum"))
        if col == "tx_bruta_eb":
            agg[col] = agg.obitos / agg.pop2024 * 1e5
        elif col == "tx_homicidio_eb":
            agg[col] = agg.hom / agg.pop2024 * 1e5
        elif col == "rmp_eb":
            agg[col] = agg.obs / agg.esp
        else:
            agg[col] = agg.v / agg.w.replace(0, np.nan)
        st.caption("No nível UF, as taxas e a RMP são calculadas com os totais da UF; os demais indicadores são a média dos municípios ponderada pela população.")
        mapa(agg.assign(rotulo=agg.uf), ind, nivel="UF")
        sel = None
    else:
        sel = mapa(dados, ind)
    st.caption("Passe o mouse para ver os valores; use a rolagem para aproximar. Clique em um município para ver o resumo.")
    if sel:
        cartao_municipio(sel)

    cfg = INDICADORES[ind]
    if cfg["tipo"] != "cat":
        col = cfg["col"]
        st.subheader("Maiores e menores valores")
        st.caption("Somente municípios com pelo menos 20 mil habitantes, para evitar valores instáveis.")
        base = dados[(dados.pop2024 >= 20000) & dados[col].notna()]
        a, b = st.columns(2)
        cols = ["rotulo", col, "pop2024"]
        ren = {"rotulo": "Município", col: ind.split(" (")[0], "pop2024": "População"}
        a.markdown("**Maiores**")
        cc = {"População": st.column_config.NumberColumn(format="localized"),
              ren[col]: st.column_config.NumberColumn(format=f"%.{cfg.get('d', 1)}f")}
        a.dataframe(base.nlargest(10, col)[cols].rename(columns=ren), hide_index=True, width="stretch", column_config=cc)
        b.markdown("**Menores**")
        b.dataframe(base.nsmallest(10, col)[cols].rename(columns=ren), hide_index=True, width="stretch", column_config=cc)
    else:
        st.subheader("Municípios por perfil")
        cont = dados.perfil.map(PERFIL_CURTO).value_counts().rename_axis("Perfil").reset_index(name="Municípios")
        st.dataframe(cont, hide_index=True, width="stretch")

# ================================================================== 2. CAUSAS
elif pagina == "Causas de morte":
    st.title("Causas de morte")
    causas = tabela("causas_municipio.csv", dtype={"cod6": str})
    piramide = tabela("sexo_faixa_municipio.csv", dtype={"cod6": str})
    if causas is None or piramide is None:
        st.warning("Os dados de causas e de sexo/faixa etária ainda não foram adicionados à pasta `data`. "
                   "Rode o notebook `preparar_dados_dashboard.ipynb` no Colab e envie os arquivos "
                   "`causas_municipio.csv` e `sexo_faixa_municipio.csv` para o repositório.")
        st.stop()
    f = st.columns([1.2, 1.2, 2])
    regiao = f[0].selectbox("Região", ["Brasil"] + REGIOES)
    ufs = UFS if regiao == "Brasil" else sorted(DF[DF.regiao == regiao].uf.unique())
    uf = f[1].selectbox("UF", ["Todas"] + ufs)
    muns = DF if uf == "Todas" else DF[DF.uf == uf]
    if regiao != "Brasil" and uf == "Todas":
        muns = muns[muns.regiao == regiao]
    mun = f[2].selectbox("Município (opcional)", ["Todos"] + sorted(muns.rotulo.dropna()))
    if mun != "Todos":
        cods = set(DF.loc[DF.rotulo == mun, "cod6"]); nome = mun
    else:
        cods = set(muns.cod6); nome = uf if uf != "Todas" else regiao
    c = causas[causas.cod6.isin(cods)].groupby("capitulo", as_index=False).obitos.sum()
    c["pct"] = c.obitos / c.obitos.sum() * 100
    c["causa"] = c.capitulo.map(CAPITULOS).fillna(c.capitulo)
    c = c.sort_values("pct")
    total = c.obitos.sum()
    st.subheader(f"Óbitos por grupo de causas — {nome}")
    st.caption(f"{fmt(total, 0)} óbitos em 2024 · capítulos da CID-10 da causa básica")
    fig = go.Figure(go.Bar(x=c.pct, y=c.causa, orientation="h", marker_color=AZUL, marker_cornerradius=4,
                           text=[fmt(v, 1, True) for v in c.pct], textposition="outside", cliponaxis=False,
                           customdata=c.obitos, hovertemplate="%{y}<br>%{x:.1f}% · %{customdata:,.0f} óbitos<extra></extra>"))
    layout(fig, max(320, 26 * len(c)), legenda=False)
    fig.update_xaxes(title="% dos óbitos", ticksuffix="%")
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})

    st.subheader(f"Óbitos por sexo e faixa etária — {nome}")
    tipo = st.radio("Desfecho", ["Todos os óbitos", "Homicídios"], horizontal=True)
    v = "obitos" if tipo == "Todos os óbitos" else "homicidios"
    p = piramide[piramide.cod6.isin(cods)].groupby(["sexo", "faixa"], as_index=False)[v].sum()
    faixas = list(range(0, 85, 5))
    rot = {a: (f"{a}–{a + 4}" if a < 80 else "80+") for a in faixas}
    fig = go.Figure()
    for sexo, cor, sinal in [("Masculino", AZUL, -1), ("Feminino", LARANJA, 1)]:
        s = p[p.sexo == sexo].set_index("faixa")[v].reindex(faixas, fill_value=0)
        fig.add_bar(y=[rot[a] for a in faixas], x=sinal * s.values, orientation="h", name=sexo, marker_color=cor,
                    marker_cornerradius=4, customdata=s.values,
                    hovertemplate=f"{sexo} · %{{y}} anos<br>%{{customdata:,.0f}}<extra></extra>")
    mx = max(1, p[v].max())
    passo = 10 ** np.floor(np.log10(mx / 3)); passo *= next(m for m in (1, 2, 2.5, 5, 10) if mx / (passo * m) <= 4)
    tk = np.arange(0, mx + passo, passo)
    fig.update_layout(barmode="relative", bargap=0.15)
    layout(fig, 460)
    fig.update_xaxes(tickvals=list(-tk[1:]) + [0] + list(tk[1:]),
                     ticktext=[fmt(t, 0) for t in tk[1:]] + ["0"] + [fmt(t, 0) for t in tk[1:]],
                     title="Óbitos" if v == "obitos" else "Homicídios")
    fig.update_yaxes(title="Faixa etária (anos)")
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
    tot = p.groupby("sexo")[v].sum()
    if tot.sum() > 0:
        st.caption(f"Homens: {fmt(tot.get('Masculino', 0) / tot.sum() * 100, 1, True)} · "
                   f"Mulheres: {fmt(tot.get('Feminino', 0) / tot.sum() * 100, 1, True)} "
                   "(óbitos com sexo ou idade ignorados não aparecem no gráfico)")

# ================================================================== 3. MODELO
elif pagina == "Indicadores e modelo":
    st.title("Indicadores socioeconômicos e mortalidade")
    st.markdown(
        "Resultados da **regressão binomial negativa** (Fase 4), que compara municípios iguais em todos os outros "
        "aspectos e mostra quanto a mortalidade muda quando um indicador aumenta 1 desvio-padrão. "
        "**Associação, não causa:** o estudo compara municípios, não pessoas.")
    desf = st.radio("Desfecho", ["Mortalidade geral (ajustada por idade)", "Homicídios"], horizontal=True)
    rr = tabela("rr_mortalidade.csv" if desf.startswith("Mortalidade") else "rr_homicidio.csv", index_col=0, encoding="utf-8-sig")
    rr = rr.rename(columns={"razão de taxas (RR)": "rr", "IC95% inf": "lo", "IC95% sup": "hi", "variação (%)": "var", "p-valor": "p"})
    rr = rr.iloc[::-1]
    cores = np.where(rr.hi < 1, AZUL, np.where(rr.lo > 1, VERMELHO, "#9c9c9c"))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=rr.rr, y=rr.index, mode="markers",
                             marker=dict(size=11, color=cores, line=dict(color="white", width=2)),
                             error_x=dict(type="data", symmetric=False, array=rr.hi - rr.rr, arrayminus=rr.rr - rr.lo,
                                          color="#9c9c9c", thickness=2, width=4),
                             customdata=np.c_[rr["var"], rr.lo, rr.hi, rr.p],
                             hovertemplate="%{y}<br>Variação: %{customdata[0]:+.1f}%<br>IC 95%: %{customdata[1]:.3f} – %{customdata[2]:.3f}<extra></extra>"))
    fig.add_vline(x=1, line_dash="dash", line_color=TXT2)
    layout(fig, 470, legenda=False)
    fig.update_xaxes(title="Razão de taxas (1 = sem efeito) · por 1 desvio-padrão; regiões vs. Centro-Oeste")
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
    st.caption("Azul: associado a menor mortalidade · Vermelho: associado a maior mortalidade · Cinza: sem efeito significativo. "
               "A barra é o intervalo de confiança de 95%.")
    if desf.startswith("Mortalidade"):
        st.info("Renda, alfabetização e água da rede aparecem como fatores protetores. Urbanização, lixo coletado e PIB "
                "associados a **mais** mortalidade registrada, e Norte e Nordeste a **menos**, sugerem **sub-registro** de "
                "óbitos nas áreas mais pobres: mortalidade registrada baixa não significa necessariamente saúde melhor.")
    else:
        st.info("A renda tem o maior efeito protetor (−24,6% por desvio-padrão), enquanto urbanização (+30%) e porte "
                "populacional (+11,8%) se associam a mais homicídios. Este modelo não é ajustado por idade.")

    st.subheader("Relação entre um indicador e a mortalidade")
    a, b = st.columns([2, 1])
    opc = {k: v for k, v in INDICADORES.items() if v["tipo"] == "seq" and v["col"] not in ("tx_padronizada", "tx_bruta_eb", "tx_homicidio_eb", "pct_mal_def")}
    x_ind = a.selectbox("Indicador socioeconômico", list(opc))
    y_ind = b.selectbox("Mortalidade", ["Mortalidade ajustada por idade (RMP suavizada)", "Taxa de homicídios suavizada (por 100 mil hab.)"])
    xc, yc = INDICADORES[x_ind]["col"], INDICADORES[y_ind]["col"]
    d = DF.dropna(subset=[xc, yc])
    fig = go.Figure(go.Scattergl(x=d[xc], y=d[yc], mode="markers", text=d.rotulo,
                                 marker=dict(size=6, color=AZUL, opacity=0.25),
                                 hovertemplate="%{text}<br>x: %{x:,.1f}<br>y: %{y:,.2f}<extra></extra>", name="Municípios"))
    bins = pd.qcut(d[xc], 20, duplicates="drop")
    med = d.groupby(bins, observed=True).agg(x=(xc, "median"), y=(yc, "median"))
    fig.add_trace(go.Scatter(x=med.x, y=med.y, mode="lines+markers", line=dict(color=TXT, width=3),
                             marker=dict(size=8, color=TXT, line=dict(color="white", width=2)), name="Mediana por faixa do indicador"))
    layout(fig, 430)
    fig.update_xaxes(title=x_ind); fig.update_yaxes(title=y_ind.split(" (")[0])
    if "log" in xc or xc in ("renda_pc", "pib_pc"):
        fig.update_xaxes(type="log")
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
    st.caption("Cada ponto é um município. A linha escura mostra a mediana da mortalidade em 20 faixas do indicador "
               "(relação simples, sem controlar os demais indicadores).")

    st.subheader("Importância das variáveis (Random Forest)")
    imp = tabela("importancia_rf.csv", index_col=0, encoding="utf-8-sig").iloc[:, 0].sort_values()
    fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=AZUL, marker_cornerradius=4,
                           hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    layout(fig, 400, legenda=False)
    fig.update_xaxes(title="Queda no R² ao embaralhar a variável")
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
    av = tabela("avaliacao_modelos.csv", encoding="utf-8-sig")
    if av is not None:
        with st.expander("Desempenho dos modelos (conjunto de teste)"):
            t = av[["modelo", "R² teste", "RMSE teste", "MAE teste", "ranking"]].rename(
                columns={"modelo": "Modelo", "ranking": "Posição"})
            st.dataframe(t, hide_index=True, width="stretch")

# ================================================================== 4. PRIORIDADES
elif pagina == "Municípios prioritários":
    st.title("Perfis de municípios e prioridades")
    st.markdown("O **k-means** agrupou os municípios por **vulnerabilidade socioeconômica** e **mortalidade ajustada por "
                "idade**. Os municípios **prioritários** combinam alta vulnerabilidade e mortalidade acima do esperado.")
    cont = DF.perfil.value_counts()
    c = st.columns(4)
    for i, p in enumerate(PERFIL_COR):
        sub = DF[DF.perfil == p]
        c[i].markdown(f"<div style='border-left:6px solid {PERFIL_COR[p]};padding-left:10px'>"
                      f"<div style='font-size:13px;color:{TXT2}'>{PERFIL_CURTO[p]}</div>"
                      f"<div style='font-size:26px;font-weight:600'>{fmt(cont.get(p, 0), 0)}</div>"
                      f"<div style='font-size:13px;color:{TXT2}'>{fmt(sub.pop2024.sum() / 1e6, 1)} milhões de hab.</div></div>",
                      unsafe_allow_html=True)
    st.write("")
    f = st.columns(2)
    regiao = f[0].selectbox("Região", ["Todas"] + REGIOES)
    ufs = UFS if regiao == "Todas" else sorted(DF[DF.regiao == regiao].uf.unique())
    uf = f[1].selectbox("UF", ["Todas"] + ufs)
    dados = filtrar(DF, regiao, uf)
    sel = mapa(dados, "Perfil do município (k-means)", chave="mapa_perfil", altura=520)
    if sel:
        cartao_municipio(sel)

    fig = go.Figure()
    for p, cor in PERFIL_COR.items():
        s = dados[dados.perfil == p]
        fig.add_trace(go.Scattergl(x=s.indice_vulnerabilidade, y=s.rmp_eb, mode="markers", name=PERFIL_CURTO[p],
                                   marker=dict(size=6, color=cor, opacity=0.6), text=s.rotulo,
                                   hovertemplate="%{text}<br>Vulnerabilidade: %{x:.2f}<br>RMP suav.: %{y:.2f}<extra></extra>"))
    fig.add_hline(y=1, line_dash="dash", line_color=TXT2)
    layout(fig, 430)
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title="Índice de vulnerabilidade (alto = mais vulnerável)"); fig.update_yaxes(title="RMP suavizada (1 = esperado)")
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
    st.caption("Cada ponto é um município, com a cor do seu perfil (mesmas cores do mapa). A linha tracejada marca a "
               "mortalidade esperada para a idade da população.")

    st.subheader("Lista de municípios prioritários")
    pri = dados[dados.perfil == "Alta vulnerabilidade e mortalidade acima do esperado"].copy()
    pri = pri.sort_values(["rmp_eb"], ascending=False)
    t = pri[["municipio", "uf", "pop2024", "rmp_eb", "razao_obs_prev", "tx_homicidio_eb", "renda_pc", "pct_esgoto_adequado", "pct_mal_def"]].rename(columns={
        "municipio": "Município", "uf": "UF", "pop2024": "População", "rmp_eb": "RMP suavizada",
        "razao_obs_prev": "Observado ÷ previsto", "tx_homicidio_eb": "Homicídios/100 mil (suav.)",
        "renda_pc": "Renda pc (R$)", "pct_esgoto_adequado": "Esgoto adequado (%)", "pct_mal_def": "Mal definidas (%)"})
    st.caption(f"{fmt(len(t), 0)} municípios · ordenados pela RMP suavizada")
    st.dataframe(t, hide_index=True, width="stretch", height=380,
                 column_config={"População": st.column_config.NumberColumn(format="localized"),
                                "RMP suavizada": st.column_config.NumberColumn(format="%.2f"),
                                "Observado ÷ previsto": st.column_config.NumberColumn(format="%.2f"),
                                "Homicídios/100 mil (suav.)": st.column_config.NumberColumn(format="%.1f"),
                                "Renda pc (R$)": st.column_config.NumberColumn(format="%.0f"),
                                "Esgoto adequado (%)": st.column_config.NumberColumn(format="%.1f"),
                                "Mal definidas (%)": st.column_config.NumberColumn(format="%.1f")})
    st.download_button("Baixar lista (CSV)", t.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
                       "municipios_prioritarios.csv", "text/csv")
    st.caption("Municípios com alta vulnerabilidade e mortalidade **abaixo** do esperado também merecem atenção: "
               "a mortalidade baixa pode refletir sub-registro de óbitos.")

# ================================================================== 5. FICHA
elif pagina == "Ficha do município":
    st.title("Ficha do município")
    lista = sorted(DF.rotulo.dropna())
    padrao = lista.index("São Luís (MA)") if "São Luís (MA)" in lista else 0
    esc = st.selectbox("Município", lista, index=padrao)
    r = DF[DF.rotulo == esc].iloc[0]
    uf_df = DF[DF.uf == r.uf]
    st.caption(f"{r.regiao} · porte: {r.porte} habitantes · código IBGE {r.cod7}")
    if isinstance(r.perfil, str):
        st.markdown(f"<div style='border-left:6px solid {PERFIL_COR[r.perfil]};padding:6px 12px;background:#f9f9f9'>"
                    f"<b>Perfil:</b> {PERFIL_CURTO[r.perfil]}</div>", unsafe_allow_html=True)
    st.write("")
    c = st.columns(4)
    c[0].metric("População 2024", fmt(r.pop2024, 0))
    c[1].metric("Óbitos 2024", fmt(r.obitos, 0))
    c[2].metric("Homicídios 2024", fmt(r.obitos_homicidio, 0))
    c[3].metric("Causas mal definidas", fmt(r.pct_mal_def, 1, True),
                help="Mais de 10% indica baixa qualidade da informação sobre causas")

    st.subheader("Mortalidade")
    c = st.columns(3)
    c[0].metric("RMP suavizada", fmt(r.rmp_eb, 2), help="1 = mortalidade esperada para a idade da população")
    c[1].metric("Óbitos esperados pela idade", fmt(r.obitos_esperados, 0))
    c[2].metric("Observado ÷ previsto pelo modelo", fmt(r.razao_obs_prev, 2),
                help="Acima de 1: morre mais do que as condições socioeconômicas do município explicam")
    linhas = [
        ("Taxa padronizada por idade (por 100 mil)", "tx_padronizada", 1),
        ("Taxa bruta (por 100 mil)", "tx_bruta", 1),
        ("Taxa de homicídios suavizada (por 100 mil)", "tx_homicidio_eb", 1),
        ("Renda domiciliar per capita (R$)", "renda_pc", 0),
        ("Alfabetização (%)", "pct_alfabetizacao", 1),
        ("Esgotamento adequado (%)", "pct_esgoto_adequado", 1),
        ("Água da rede geral (%)", "pct_agua_rede", 1),
        ("Lixo coletado (%)", "pct_lixo_coletado", 1),
        ("População urbana (%)", "pct_urbana", 1),
        ("PIB per capita (R$)", "pib_pc", 0),
    ]
    t = pd.DataFrame([(n, fmt(r[c_], d), fmt(uf_df[c_].median(), d), fmt(DF[c_].median(), d)) for n, c_, d in linhas],
                     columns=["Indicador", esc, f"Mediana dos municípios de {r.uf}", "Mediana do Brasil"])
    st.dataframe(t, hide_index=True, width="stretch")

    causas = tabela("causas_municipio.csv", dtype={"cod6": str})
    if causas is not None:
        cm = causas[causas.cod6 == r.cod6].copy()
        if len(cm):
            cm["causa"] = cm.capitulo.map(CAPITULOS).fillna(cm.capitulo)
            cm["pct"] = cm.obitos / cm.obitos.sum() * 100
            cm = cm.nlargest(8, "obitos").sort_values("pct")
            st.subheader("Principais grupos de causas")
            fig = go.Figure(go.Bar(x=cm.pct, y=cm.causa, orientation="h", marker_color=AZUL, marker_cornerradius=4,
                                   text=[fmt(v, 1, True) for v in cm.pct], textposition="outside", cliponaxis=False,
                                   customdata=cm.obitos, hovertemplate="%{y}: %{customdata:,.0f} óbitos<extra></extra>"))
            layout(fig, 320, legenda=False); fig.update_xaxes(title="% dos óbitos do município", ticksuffix="%")
            st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
    if r.pop2024 < 5000 if pd.notna(r.pop2024) else False:
        st.caption("Município com menos de 5 mil habitantes: poucos óbitos mudam muito as taxas; prefira os valores suavizados.")

# ================================================================== 6. SOBRE
else:
    st.title("Sobre os dados e o método")
    st.markdown("""
**Objetivo.** Apoiar a gestão em saúde pública na identificação de desigualdades territoriais na mortalidade e de
municípios prioritários, relacionando a mortalidade aos indicadores socioeconômicos.

**Fontes**
- Óbitos: Sistema de Informações sobre Mortalidade (SIM/DATASUS), dados definitivos de 2024, por município de residência.
- População 2024 e PIB municipal 2023: IBGE (SIDRA).
- Indicadores socioeconômicos e estrutura etária: Censo Demográfico 2022 (IBGE/SIDRA).
- Malha municipal: IBGE.

**Principais medidas**
- **Taxa padronizada por idade**: mortalidade se todos os municípios tivessem a estrutura etária do Brasil (Censo 2022).
- **RMP (razão de mortalidade padronizada)**: óbitos observados ÷ esperados para a idade da população; 1 = o esperado.
- **Valores suavizados**: correção bayesiana empírica que reduz a instabilidade dos municípios pequenos.
- **Observado ÷ previsto**: compara os óbitos com o previsto pela regressão binomial negativa para as condições
  socioeconômicas do município.
- **Perfis**: k-means sobre o índice de vulnerabilidade (PCA de seis indicadores do Censo) e a RMP suavizada.

**Limitações**
- Estudo ecológico e transversal: mostra **associações entre municípios**, não causas nem efeitos sobre pessoas.
- Indicadores do Censo 2022 combinados com óbitos de 2024.
- Possível **sub-registro** de óbitos em áreas mais pobres: mortalidade registrada baixa não é necessariamente saúde melhor.
- Não incluídos: desigualdade de renda (índice de Gini), oferta de serviços de saúde (CNES) e análise espacial.

**Atualização.** Os dados são processados nos notebooks do projeto (Google Colab) e salvos como arquivos na pasta
`data` deste repositório. Quando um novo ano do SIM for publicado como definitivo, basta rodar os notebooks e substituir
os arquivos: o painel se atualiza automaticamente. O painel não consulta o DATASUS a cada acesso.
""")
    falt = DF[~DF.cod7.isin({f["properties"]["id"] for f in malha("malha_municipios.geojson")["features"]})]
    if len(falt):
        st.caption("Municípios sem contorno na malha usada no mapa (criados recentemente): " +
                   ", ".join(falt.rotulo.tolist()) + ". Eles aparecem nas tabelas e na ficha.")
    st.caption("Projeto da disciplina Ciência de Dados (UFMA) · metodologia CRISP-DM · Sabryna Rodrigues Araújo")
