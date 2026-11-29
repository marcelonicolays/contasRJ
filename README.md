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
```

## Instalação e Configuração

### Pré-requisitos

- Python 3.9 ou superior
- PostgreSQL (ou conta no Supabase)
- Power BI Desktop (para visualizar o painel)
- Bibliotecas Python listadas em `Python/requirements.txt` (pandas, scikit-learn, SQLAlchemy, etc.)

### Passos para reprodução

1. **Clone o repositório**

   ```bash
   git clone https://github.com/marcelonicolays/contasRJ.git
   cd contasRJ
   ```

2. **Instale as dependências**

   ```bash
   pip install -r Python/requirements.txt
   ```

3. **Configure o banco de dados**

   - Crie um banco PostgreSQL (local ou no Supabase).
   - Execute o script `Postgres/schema_postgresql_compras_rj.sql` para criar as tabelas e a visão `vw_compras_anomalas`.

4. **Execute o ETL (carga dos dados)**

   - Ajuste as credenciais de conexão no script `Python/etl_import_postgres_v3.py` (utilize variáveis de ambiente para segurança).
   - Execute o script para carregar os dados tratados no banco.

5. **Execute os notebooks**

   - `compras_diretas_rj.ipynb`: coleta, tratamento e análise exploratória.
   - `PAE4_ML.ipynb`: pipeline de Machine Learning (K-Means e Isolation Forest). Os resultados são gravados no banco e exportados para `compras_diretas_ml_completo.parquet`.

6. **Visualização**

   - Abra `Painel/painel.pbix` no Power BI Desktop (a página “Visão Geral” já está construída).
   - Para o aplicativo Streamlit, navegue até a pasta `Frontend` e execute o comando correspondente (consulte o README interno, se disponível).

## Resultados Alcançados

A base tratada contém **19.676 registros** de itens de compras diretas, distribuídos em **11.452 processos**, **3.755 fornecedores** e **97 unidades contratantes**, totalizando aproximadamente **R$ 17,03 bilhões**.

### Principais insights da análise exploratória

- **321 processos** acima de R$ 10 milhões concentram cerca de **R$ 10,57 bilhões** (mais de 60% do total).
- Concentração de gastos nas áreas de **saúde e educação**; no Departamento de Trânsito, o aluguel do prédio central representa mais de 40% das compras diretas da unidade.
- Mediana de **R$ 52.500,00** por processo, com forte assimetria à direita.

### Detecção de anomalias

- **Isolation Forest** (contaminação 5%) sinalizou **984 itens** como discrepantes.
- **K-Means** (k = 34) classificou **823 itens** em clusters divergentes.
- **561 itens** foram apontados por **ambos os métodos**, distribuídos em **222 processos** – este é o grupo prioritário para análise posterior.

## Limitações

- A análise baseia-se exclusivamente nos campos disponibilizados pela API do TCE-RJ.
- Os resultados dos modelos são **indicativos** e não substituem auditoria manual.
- Os dados de 2026 cobrem apenas até junho.
- A seleção dos clusters divergentes foi feita pela distância ao centro global, sem rotulagem externa para validação.

## Autores

- **Andre Luis Chaves Madeira** – RGU: 12510742
- **Marcelo Nicolay Santos** – RGU: 12510824
- **Rômulo Luiz Mantovane de Oliveira** – RGU: 12520155

**Orientador**: Prof. Rodolfo Nicolay  
**Instituição**: Universidade Católica de Petrópolis (UCP) – Centro de Ciências Exatas e Tecnologia  
**Curso**: Ciência de Dados e Business Intelligence  
**Projeto**: Projetos e Atividades de Extensão (PAE) – 2026

## Referências Principais

- **TCE-RJ**. API de Compras Diretas do Estado do Rio de Janeiro. Disponível em: [https://dados.tcerj.tc.br](https://dados.tcerj.tc.br). Acesso em: 22 set. 2026.
- **SOARES, C. C. S.; PIANA, B. B.** Inteligência analítica de controle externo: tratamento de dados e avanços no combate à fraude e corrupção. *Revista do TCE-RJ*, Rio de Janeiro, n. 6, p. 44-50, 2024.