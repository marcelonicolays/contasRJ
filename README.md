# contasRJ – Detecção de Anomalias e Painel Analítico das Compras Diretas do Estado do Rio de Janeiro

## Visão Geral

Este repositório reúne a solução técnica desenvolvida no âmbito do projeto de extensão **“Detecção de Anomalias e Painel Analítico de Transparência nas Compras Diretas do Estado do Rio de Janeiro”**, do curso de Ciência de Dados e Business Intelligence da Universidade Católica de Petrópolis (UCP).

O objetivo é fornecer um ambiente analítico que permita **identificar padrões, concentrações de gastos e registros discrepantes** nas compras diretas (sem licitação) realizadas por órgãos do Governo do Estado do Rio de Janeiro. A análise utiliza dados abertos disponibilizados pelo **TCE-RJ** (Tribunal de Contas do Estado do Rio de Janeiro) referentes ao período de **janeiro de 2023 a junho de 2026**.

A solução contempla:

- Extração e tratamento dos dados da API do TCE-RJ;
- Modelagem em **Star Schema** e carga em banco **PostgreSQL** (hospedado no Supabase);
- Análise exploratória e aplicação de modelos de *Machine Learning* não supervisionados (**K-Means** e **Isolation Forest**) para sinalizar possíveis anomalias;
- Painel interativo em **Power BI** (em desenvolvimento) e aplicativo complementar em **Streamlit** para consulta pública.

> **Importante**: os registros apontados pelos modelos são **sinais para análise posterior**, não constituindo comprovação de fraude ou irregularidade.

## Funcionalidades

- **Coleta e tratamento automatizado** dos dados de compras diretas via API do TCE-RJ.
- **Banco de dados relacional em Star Schema** com tabelas de dimensão (`dim_unidade`, `dim_fornecedor`, `dim_afastamento`, `dim_processo`) e tabela fato (`fato_item_compra`).
- **Pipeline de Machine Learning** com:
  - `RobustScaler` para padronização de variáveis monetárias assimétricas;
  - `Isolation Forest` (300 árvores, contaminação de 5%) para detecção de outliers;
  - `K-Means` (k = 34, escolhido por Cotovelo e Silhueta) para agrupamento e identificação de clusters divergentes.
- **Análise exploratória** com estatísticas descritivas, rankings de fornecedores, curva de Pareto e evolução temporal.
- **Painel em Power BI** (página “Visão Geral” concluída) e **aplicativo Streamlit** para consulta aos processos e resultados.
- **Documentação e notebooks** que permitem a reprodução das etapas.

## Arquitetura e Tecnologias

| Camada | Tecnologias |
|--------|-------------|
| Coleta e tratamento | Python (pandas, NumPy), API de Dados Abertos do TCE-RJ |
| Armazenamento | PostgreSQL (Supabase), SQLAlchemy |
| Modelagem | Star Schema (script `schema_postgresql_compras_rj.sql`) |
| Machine Learning | scikit-learn (K-Means, Isolation Forest, RobustScaler), matplotlib |
| Visualização | Power BI (arquivo `painel.pbix`), Streamlit |
| Versionamento | Git e GitHub |

## Estrutura do Repositório

```text
contasRJ/
├── Frontend/                # Aplicação Streamlit
├── Painel/                  # Arquivo .pbix do Power BI
├── Postgres/                # Scripts SQL (schema e consultas)
│   └── schema_postgresql_compras_rj.sql
├── Python/                  # Scripts de ETL e utilitários
│   └── etl_import_postgres_v3.py
├── PAE4_ML.ipynb            # Pipeline definitivo de Machine Learning
├── compras_diretas_rj.ipynb # Notebook de coleta, tratamento e análise exploratória
├── df_limpo.csv             # Base tratada (19.676 registros)
├── compras_diretas_ml_completo.parquet  # Base com resultados dos modelos (33 colunas)
├── Projeto_final.pdf        # Relatório final do projeto
└── README.md