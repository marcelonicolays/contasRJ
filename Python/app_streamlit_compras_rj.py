import urllib.parse

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sqlalchemy import create_engine

# ==============================================================================
# PARÂMETROS DO MODELO FINAL (PAE4_ML.ipynb / Projeto_final)
# ==============================================================================
REPO_RAW = "https://raw.githubusercontent.com/marcelonicolays/contasRJ/main"
URL_PARQUET_ML = f"{REPO_RAW}/compras_diretas_ml_completo.parquet"
URL_CSV_LIMPO = f"{REPO_RAW}/df_limpo.csv"

K_FINAL = 34                                  # K-Means: k escolhido (testados k = 20 a 39)
SILHUETA_K_FINAL = 0.367                      # Coeficiente de Silhueta para k = 34
N_INIT_FINAL = 5
CLUSTERS_DIVERGENTES = [16, 2, 25, 10, 32]    # 5 clusters mais distantes do centro global
IF_ARVORES = 300                              # Isolation Forest: n_estimators
IF_CONTAMINACAO = 0.05                        # Isolation Forest: contamination
FEATURES_MODELO = [
    "log do valor unitário",
    "log do valor do processo",
    "log da quantidade",
    "proporção do valor do item no valor do processo",
]

CLASSES = [
    "Anomalia nos dois métodos",
    "Somente Isolation Forest",
    "Somente K-Means",
    "Normal nos dois métodos",
]
CORES_CLASSES = {
    "Anomalia nos dois métodos": "#B91C1C",
    "Somente Isolation Forest": "#F59E0B",
    "Somente K-Means": "#6366F1",
    "Normal nos dois métodos": "#9CA3AF",
}

COLUNAS_ML = [
    "cluster_kmeans", "anomalia_kmeans", "anomalia_isolation_forest",
    "score_isolation_forest", "distancia_centroide_kmeans",
]

# ==============================================================================
# CONFIGURAÇÃO DA PÁGINA STREAMLIT
# ==============================================================================
st.set_page_config(
    page_title="Portal de Transparência e Auditoria - Compras RJ",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        color: #1E3A8A;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .stApp {
        background-color: #FAFAFA;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# CABEÇALHO DA APLICAÇÃO
# ==============================================================================
st.markdown('<div class="main-header">🏛️ Portal de Transparência e Auditoria de Compras Diretas</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Estado do Rio de Janeiro — compras diretas sem licitação de jan/2023 a jun/2026 '
    '(dados abertos do TCE-RJ) — Consulta Pública, Análise Dimensional e Machine Learning Não Supervisionado</div>',
    unsafe_allow_html=True
)

# ==============================================================================
# SIDEBAR - CONFIGURAÇÃO DE CONEXÃO
# ==============================================================================
st.sidebar.image("https://img.icons8.com/color/96/000000/government.png", width=70)
st.sidebar.title("⚙️ Conexão & Origem")

origem_dados = st.sidebar.radio(
    "Selecione a Origem dos Dados:",
    ["Repositório GitHub (resultados do modelo)", "Supabase (PostgreSQL Cloud)"],
    index=0
)

if origem_dados == "Supabase (PostgreSQL Cloud)":
    st.sidebar.subheader("🔑 Credenciais do Supabase")
    st.sidebar.caption("As credenciais não ficam gravadas no código.")
    db_host = st.sidebar.text_input("Host", value="aws-0-sa-east-1.pooler.supabase.com")
    db_user = st.sidebar.text_input("Usuário", value="")
    db_pass = st.sidebar.text_input("Senha", type="password", value="")
    db_port = st.sidebar.text_input("Porta", value="6543")
    db_name = st.sidebar.text_input("Database", value="postgres")


# ==============================================================================
# FUNÇÕES DE CARGA E PADRONIZAÇÃO
# ==============================================================================
def classificar(df):
    """Classificação conjunta K-Means x Isolation Forest (Quadro 2 do relatório)."""
    km = df["anomalia_kmeans"] == 1
    iforest = df["anomalia_isolation_forest"] == 1
    df["classificacao"] = np.select(
        [km & iforest, iforest & ~km, km & ~iforest],
        CLASSES[:3],
        default=CLASSES[3],
    )
    return df


def tem_ml(df):
    return all(c in df.columns for c in COLUNAS_ML) and df["cluster_kmeans"].notna().any()


def padronizar(df):
    df["ValorProcesso"] = pd.to_numeric(df["ValorProcesso"], errors="coerce").fillna(0.0)
    df["ValorUnitario"] = pd.to_numeric(df["ValorUnitario"], errors="coerce").fillna(0.0)
    df["Quantidade"] = pd.to_numeric(df["Quantidade"], errors="coerce").fillna(1.0)
    df["DataAprovacao"] = pd.to_datetime(df["DataAprovacao"], errors="coerce")
    for col in ["Processo", "Unidade", "FornecedorVencedor", "Objeto", "Item", "Afastamento"]:
        if col not in df.columns:
            df[col] = "Não informado"
        df[col] = df[col].fillna("Não informado")

    if tem_ml(df):
        for c in ["cluster_kmeans", "anomalia_kmeans", "anomalia_isolation_forest"]:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)
        df = classificar(df)
    return df


@st.cache_data(ttl=3600)
def carregar_dados_github():
    """Lê a base com os resultados do pipeline definitivo (PAE4_ML.ipynb)."""
    try:
        df = pd.read_parquet(URL_PARQUET_ML)
        df = df.rename(columns={
            "numero_processo": "Processo",
            "ano_processo": "AnoProcesso",
            "data_aprovacao": "DataAprovacao",
            "objeto": "Objeto",
            "valor_total_processo": "ValorProcesso",
            "unidade": "Unidade",
            "fornecedor": "FornecedorVencedor",
            "afastamento": "Afastamento",
            "enquadramento_legal": "EnquadramentoLegal",
            "item": "Item",
            "quantidade": "Quantidade",
            "valor_unitario": "ValorUnitario",
        })
        return padronizar(df), {"fonte": "compras_diretas_ml_completo.parquet"}
    except Exception as e:
        aviso = f"Não foi possível ler o parquet com os resultados do modelo ({e}). Usando df_limpo.csv, sem resultados de ML."

    df = pd.read_csv(URL_CSV_LIMPO, sep=None, engine="python", encoding="utf-8-sig")
    df.columns = df.columns.astype(str).str.strip()
    df = df.rename(columns={"Fornecedor": "FornecedorVencedor", "Ano": "AnoProcesso"})
    if "Quantidade" in df.columns:
        df["Quantidade"] = df["Quantidade"].astype(str).str.replace(",", ".", regex=False)
    return padronizar(df), {"fonte": "df_limpo.csv", "aviso": aviso}


@st.cache_data(ttl=600)
def carregar_dados_supabase(host, user, password, port, dbname):
    senha_esc = urllib.parse.quote_plus(password)
    uri = f"postgresql://{user}:{senha_esc}@{host}:{port}/{dbname}?sslmode=require"
    engine = create_engine(uri)

    # Colunas de ML gravadas na tabela fato pelo notebook PAE4_ML.ipynb
    query = """
    SELECT
        p.numero_processo AS "Processo",
        p.ano_processo AS "AnoProcesso",
        p.data_aprovacao AS "DataAprovacao",
        p.objeto AS "Objeto",
        p.valor_total_processo AS "ValorProcesso",
        u.nome_unidade AS "Unidade",
        f.nome_fornecedor AS "FornecedorVencedor",
        a.tipo_afastamento AS "Afastamento",
        a.enquadramento_legal AS "EnquadramentoLegal",
        fi.descricao_item AS "Item",
        fi.quantidade AS "Quantidade",
        fi.valor_unitario AS "ValorUnitario",
        fi.cluster_kmeans,
        fi.anomalia_kmeans,
        fi.flag_anomalia_isolation_forest AS anomalia_isolation_forest,
        fi.score_isolation_forest,
        fi.distancia_centroide_kmeans
    FROM fato_item_compra fi
    JOIN dim_processo p ON fi.id_processo = p.id_processo
    JOIN dim_unidade u ON fi.id_unidade = u.id_unidade
    JOIN dim_fornecedor f ON fi.id_fornecedor = f.id_fornecedor
    JOIN dim_afastamento a ON fi.id_afastamento = a.id_afastamento;
    """
    df = pd.read_sql(query, engine)
    for c in ["score_isolation_forest", "distancia_centroide_kmeans"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return padronizar(df), {"fonte": "Supabase (fato_item_compra)"}


def total_por_processo(df):
    """Soma o valor de cada processo uma única vez (vários itens por processo)."""
    return df.drop_duplicates(subset="Processo")["ValorProcesso"].sum()


def brl(valor):
    return f"R$ {valor:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


# ==============================================================================
# CARGA DOS DADOS
# ==============================================================================
if origem_dados == "Repositório GitHub (resultados do modelo)":
    with st.spinner("Carregando dados do repositório..."):
        df_raw, meta = carregar_dados_github()
else:
    if db_user == "" or db_pass == "":
        st.warning("⚠️ Informe usuário e senha do Supabase na barra lateral para conectar ao banco.")
        st.stop()
    try:
        with st.spinner("Conectando e buscando dados no Supabase..."):
            df_raw, meta = carregar_dados_supabase(db_host, db_user, db_pass, db_port, db_name)
    except Exception as e:
        st.error(f"❌ Erro ao conectar no Supabase: {e}")
        st.stop()

TEM_ML = tem_ml(df_raw)
if meta.get("aviso"):
    st.warning(meta["aviso"])
st.sidebar.caption(f"Fonte carregada: {meta['fonte']} — {len(df_raw):,} itens".replace(",", "."))

AVISO_SINAIS = (
    "⚠️ Os registros apontados pelos modelos são **sinais para análise posterior**, e não comprovação "
    "de fraude ou irregularidade. A análise usa apenas os campos publicados pela API do TCE-RJ."
)

# ==============================================================================
# ABAS PRINCIPAIS DO APLICATIVO
# ==============================================================================
tab1, tab2, tab3 = st.tabs([
    "🔍 Consulta Pública de Processos",
    "🤖 Análise Não Supervisionada (ML)",
    "📊 Painel Gerencial (Power BI)"
])

# ------------------------------------------------------------------------------
# TAB 1: CONSULTA PÚBLICA E FILTROS INTERATIVOS
# ------------------------------------------------------------------------------
with tab1:
    st.subheader("Filtros de Pesquisa Ativa")

    col_f1, col_f2, col_f3 = st.columns(3)
    with col_f1:
        busca_texto = st.text_input("🔎 Pesquisar por Objeto, Item ou Processo:", placeholder="Ex: Medicamento, SEI-080002...")
    with col_f2:
        unidades_opt = ["Todas"] + sorted(df_raw["Unidade"].dropna().astype(str).unique())
        sel_unidade = st.selectbox("🏢 Unidade / Órgão:", unidades_opt)
    with col_f3:
        fornecedores_opt = ["Todos"] + sorted(df_raw["FornecedorVencedor"].dropna().astype(str).unique())
        sel_fornecedor = st.selectbox("🏢 Fornecedor Vencedor:", fornecedores_opt)

    col_f4, col_f5, col_f6 = st.columns(3)
    with col_f4:
        afast_opt = ["Todos"] + sorted(df_raw["Afastamento"].dropna().astype(str).unique())
        sel_afast = st.selectbox("📑 Tipo de afastamento:", afast_opt)
    with col_f5:
        anos = sorted(pd.Series(df_raw["DataAprovacao"].dt.year).dropna().astype(int).unique())
        sel_anos = st.multiselect("📅 Ano de aprovação:", anos, default=anos)
    with col_f6:
        if TEM_ML:
            sel_classes = st.multiselect(
                "🚨 Classificação pelos modelos:", CLASSES, default=CLASSES,
                help="Classificação conjunta K-Means (clusters divergentes) e Isolation Forest."
            )
        else:
            sel_classes = None
            st.caption("Resultados de ML indisponíveis nesta fonte.")

    val_max = float(df_raw["ValorProcesso"].max()) if df_raw["ValorProcesso"].max() > 0 else 1_000_000.0
    faixa_valor = st.slider("💰 Faixa de Valor do Processo (R$):", 0.0, val_max, (0.0, val_max))

    df_filtered = df_raw
    if busca_texto:
        mask_busca = (
            df_filtered["Objeto"].astype(str).str.contains(busca_texto, case=False, na=False, regex=False)
            | df_filtered["Item"].astype(str).str.contains(busca_texto, case=False, na=False, regex=False)
            | df_filtered["Processo"].astype(str).str.contains(busca_texto, case=False, na=False, regex=False)
        )
        df_filtered = df_filtered[mask_busca]
    if sel_unidade != "Todas":
        df_filtered = df_filtered[df_filtered["Unidade"] == sel_unidade]
    if sel_fornecedor != "Todos":
        df_filtered = df_filtered[df_filtered["FornecedorVencedor"] == sel_fornecedor]
    if sel_afast != "Todos":
        df_filtered = df_filtered[df_filtered["Afastamento"] == sel_afast]
    df_filtered = df_filtered[df_filtered["DataAprovacao"].dt.year.isin(sel_anos)]
    df_filtered = df_filtered[
        (df_filtered["ValorProcesso"] >= faixa_valor[0]) & (df_filtered["ValorProcesso"] <= faixa_valor[1])
    ]
    if TEM_ML:
        df_filtered = df_filtered[df_filtered["classificacao"].isin(sel_classes)]

    st.markdown("---")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Valor dos processos (R$)", brl(total_por_processo(df_filtered)),
              help="Cada processo é contado uma única vez.")
    m2.metric("Itens", f"{len(df_filtered):,}".replace(",", "."))
    m3.metric("Processos", f"{df_filtered['Processo'].nunique():,}".replace(",", "."))
    m4.metric("Fornecedores únicos", f"{df_filtered['FornecedorVencedor'].nunique():,}".replace(",", "."))
    if TEM_ML:
        m5.metric("Itens nos dois métodos", f"{(df_filtered['classificacao'] == CLASSES[0]).sum():,}".replace(",", "."))

    st.markdown("### Tabela de Compras Diretas")
    cols_exibir = [c for c in [
        "Processo", "DataAprovacao", "Unidade", "FornecedorVencedor", "Afastamento",
        "Objeto", "Item", "Quantidade", "ValorUnitario", "ValorProcesso",
        "classificacao", "cluster_kmeans", "score_isolation_forest",
    ] if c in df_filtered.columns]
    st.dataframe(df_filtered[cols_exibir], width="stretch", height=400, hide_index=True)

    csv_bytes = df_filtered[cols_exibir].to_csv(index=False, sep=";").encode("utf-8-sig")
    st.download_button(
        label="📥 Exportar Consulta para CSV",
        data=csv_bytes,
        file_name="consulta_compras_diretas_rj.csv",
        mime="text/csv"
    )
    if TEM_ML:
        st.caption(AVISO_SINAIS)

# ------------------------------------------------------------------------------
# TAB 2: ANÁLISE NÃO SUPERVISIONADA DE MACHINE LEARNING
# ------------------------------------------------------------------------------
with tab2:
    st.subheader(f"Modelagem Não Supervisionada: K-Means (k = {K_FINAL}) e Isolation Forest")

    if not TEM_ML:
        st.warning(
            "A fonte carregada não contém os resultados dos modelos. Use o repositório "
            "(compras_diretas_ml_completo.parquet) ou o Supabase após a execução do PAE4_ML.ipynb."
        )
    else:
        st.markdown(
            f"""
O pipeline definitivo (notebook **PAE4_ML.ipynb**) usa quatro variáveis — {", ".join(FEATURES_MODELO)} —
padronizadas com **RobustScaler**, mais adequado à forte assimetria dos valores monetários.

- **Isolation Forest**: {IF_ARVORES} árvores e contaminação de {IF_CONTAMINACAO:.0%}.
- **K-Means**: testados k de 20 a 39 (método do Cotovelo e Coeficiente de Silhueta); escolhido
  **k = {K_FINAL}** (clusters numerados de 0 a {K_FINAL - 1}), silhueta de {SILHUETA_K_FINAL:.3f}, n_init = {N_INIT_FINAL}.
  Os cinco clusters mais distantes do centro global ({", ".join(map(str, CLUSTERS_DIVERGENTES))}) foram classificados como divergentes.
- Os itens apontados **pelos dois métodos** formam o grupo prioritário para análise posterior.
"""
        )
        st.info(AVISO_SINAIS)

        n_total = len(df_raw)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Clusters K-Means", f"{df_raw['cluster_kmeans'].nunique()}")
        k2.metric("Itens em clusters divergentes", f"{int(df_raw['anomalia_kmeans'].sum()):,}".replace(",", "."))
        k3.metric("Itens discrepantes (Isolation Forest)", f"{int(df_raw['anomalia_isolation_forest'].sum()):,}".replace(",", "."))
        ambos = df_raw[df_raw["classificacao"] == CLASSES[0]]
        k4.metric("Itens nos dois métodos", f"{len(ambos):,}".replace(",", "."),
                  help=f"{ambos['Processo'].nunique()} processos")

        st.markdown("#### Comparação entre K-Means e Isolation Forest")
        quadro = (
            df_raw.groupby("classificacao")
            .agg(Itens=("Processo", "size"), Processos=("Processo", "nunique"))
            .reindex(CLASSES)
            .fillna(0)
            .astype(int)
        )
        quadro.insert(1, "% da base", (quadro["Itens"] / n_total * 100).round(2))
        quadro.index.name = "Classificação"
        st.dataframe(quadro, width="stretch")

        col_c1, col_c2 = st.columns(2)
        with col_c1:
            st.markdown("#### Distribuição de Itens por Cluster")
            counts_cluster = (
                df_raw["cluster_kmeans"].value_counts()
                .reindex(range(K_FINAL), fill_value=0)
                .rename_axis("Cluster").reset_index(name="Itens")
            )
            counts_cluster["Tipo"] = np.where(
                counts_cluster["Cluster"].isin(CLUSTERS_DIVERGENTES), "Divergente", "Regular"
            )
            fig_cluster = px.bar(
                counts_cluster, x="Cluster", y="Itens", color="Tipo",
                color_discrete_map={"Divergente": "#B91C1C", "Regular": "#1E3A8A"},
                title=f"Tamanho dos {K_FINAL} clusters do K-Means",
            )
            fig_cluster.update_xaxes(type="category")
            st.plotly_chart(fig_cluster, width="stretch")

        with col_c2:
            st.markdown("#### Valor Unitário vs. Score do Isolation Forest")
            amostra = pd.concat([
                df_raw[df_raw["classificacao"] != CLASSES[3]],
                df_raw[df_raw["classificacao"] == CLASSES[3]].sample(
                    n=min(3000, (df_raw["classificacao"] == CLASSES[3]).sum()), random_state=42
                ),
            ])
            amostra = amostra[amostra["ValorUnitario"] > 0]
            fig_scatter = px.scatter(
                amostra,
                x="ValorUnitario",
                y="score_isolation_forest",
                color="classificacao",
                color_discrete_map=CORES_CLASSES,
                category_orders={"classificacao": CLASSES},
                hover_data=["Processo", "Unidade", "FornecedorVencedor", "Item", "cluster_kmeans"],
                log_x=True,
                opacity=0.6,
                labels={"score_isolation_forest": "Score Isolation Forest", "ValorUnitario": "Valor unitário (R$)"},
                title="Itens sinalizados e amostra de 3.000 itens normais",
            )
            st.plotly_chart(fig_scatter, width="stretch")

        st.markdown("#### Clusters divergentes")
        resumo_div = (
            df_raw[df_raw["anomalia_kmeans"] == 1]
            .groupby("cluster_kmeans")
            .agg(
                Itens=("Processo", "size"),
                Processos=("Processo", "nunique"),
                Também_no_Isolation_Forest=("anomalia_isolation_forest", "sum"),
                Valor_unitário_mediano=("ValorUnitario", "median"),
            )
            .reindex(CLUSTERS_DIVERGENTES)
        )
        resumo_div.index.name = "Cluster"
        st.dataframe(resumo_div, width="stretch")

        st.markdown("#### Top 10 itens apontados pelos dois métodos (maior score do Isolation Forest)")
        df_top = ambos.sort_values(by="score_isolation_forest", ascending=False).head(10)
        cols_top = ["Processo", "Unidade", "FornecedorVencedor", "Item", "ValorUnitario",
                    "ValorProcesso", "cluster_kmeans", "score_isolation_forest"]
        st.dataframe(df_top[cols_top], width="stretch", hide_index=True)

# ------------------------------------------------------------------------------
# TAB 3: PAINEL POWER BI (DOWNLOAD)
# ------------------------------------------------------------------------------
with tab3:
    st.subheader("Painel Executivo e Interativo do Power BI")
    st.markdown(
        "O painel gerencial foi desenvolvido no **Power BI Desktop** e está disponível para download "
        "no repositório do projeto no GitHub. Baixe o arquivo e abra-o no Power BI Desktop para explorar "
        "os indicadores das Compras Diretas do Estado do Rio de Janeiro."
    )
    st.link_button(
        "📥 Baixar painel.pbix",
        "https://github.com/marcelonicolays/contasRJ/raw/main/Painel/painel.pbix",
        type="primary",
    )
    st.caption(
        "Para abrir o arquivo, é necessário o Power BI Desktop (gratuito). "
        "Ele também pode ser acessado na pasta "
        "[Painel do repositório contasRJ](https://github.com/marcelonicolays/contasRJ/tree/main/Painel)."
    )

# ==============================================================================
# RODAPÉ
# ==============================================================================
st.markdown("---")
st.markdown(
    "🏛️ **Projetos e Atividades de Extensão (PAE) — Ciência de Dados e Business Intelligence (UCP)**  \n"
    "Fonte: API de dados abertos do TCE-RJ (compras diretas do Estado, jan/2023 a jun/2026). "
    "Desenvolvido para apoio ao controle social e à transparência das Compras Diretas do Estado do Rio de Janeiro.  \n"
    "Código: [github.com/marcelonicolays/contasRJ](https://github.com/marcelonicolays/contasRJ)"
)
