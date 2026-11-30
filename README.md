# 🏦 Banco Ágil — Agente Bancário Inteligente (Sistema Multiagente)

Plataforma conversacional de atendimento bancário desenvolvida para o **Banco Ágil**, operada por **quatro agentes especializados de IA** (**Triagem**, **Crédito**, **Entrevista de Crédito** e **Câmbio**) orquestrados via **LangGraph**. O sistema proporciona ao cliente a experiência contínua de conversar com **um único assistente virtual**, executando transições (*handoffs*) 100% implícitas no mesmo turno e garantindo determinismo matemático e segurança transacional sobre arquivos CSV locais.

---

## 1. Visão Geral do Projeto

### Contexto e Proposta de Valor
No atendimento digital bancário, clientes frequentemente transitam entre diferentes necessidades em uma mesma conversa: identificam-se, consultam seu limite de cartão, solicitam aumento de crédito, atualizam seus dados financeiros para reavaliação de score e consultam cotações de moedas estrangeiras.

O desafio do **Banco Ágil** consiste em coordenar quatro especialidades distintas de atendimento sem que o usuário final perceba divisões departamentais, repetições de contexto ou mensagens robóticas de transferência (*"Vou transferir você para o setor de crédito"*), mantendo simultaneamente o rigor de regras bancárias determinísticas.

### Objetivos do Sistema
1. **Unicidade Conversacional (*Seamless Handoff*):** Quatro agentes internos atuam sob uma única persona na interface Streamlit, transferindo o controle silenciosamente no mesmo ciclo de execução (*intra-turn routing*).
2. **Determinismo Financeiro Absoluto:** Nenhum cálculo de score, verificação de elegibilidade de crédito, validação de CPF/data ou leitura de CSV é delegado ao raciocínio probabilístico do LLM. Toda lógica matemática e validação cadastral reside em código Python determinístico validado por **Pydantic v2**.
3. **Integridade e Segurança de Dados:** Autenticação com barreira pré-atendimento (máximo de 3 tentativas sem penalizar erros de digitação de formato), escrita atômica em arquivos CSV protegida por `FileLock`, preservação estrita de zeros à esquerda em CPFs e logs JSON estruturados com mascaramento automático de CPF (LGPD).

---

## 2. Arquitetura do Sistema

### 2.1 Diagrama de Arquitetura e Fluxo Multiagente

```mermaid
graph TD
    subgraph UI ["Camada de Apresentação (Streamlit - app.py)"]
        ChatUI["Interface de Chat Unificada (Avatar Único 🏦)"]
        DebugPanel["Painel Técnico do Avaliador (Sidebar Debug)"]
    end

    subgraph Core ["Camada de Orquestração (LangGraph StateGraph)"]
        Router["Entry Router (Despachante de Turno + Barreira de Auth)"]
        Triage["Agente de Triagem (agente_triagem)"]
        Credit["Agente de Crédito (agente_credito)"]
        Interview["Agente de Entrevista de Crédito (agente_entrevista)"]
        FX["Agente de Câmbio (agente_cambio)"]
        EndNode(("END"))
    end

    subgraph Tools ["Camada de Ferramentas Determinísticas (src/tools/)"]
        T_Auth["autenticar_cliente()"]
        T_Route["transferir_atendimento() -> Command(goto=...)"]
        T_End["encerrar_atendimento()"]
        T_GetLim["consultar_limite_credito()"]
        T_ReqLim["solicitar_aumento_limite()"]
        T_CalcScore["processar_entrevista_score()"]
        T_GetFX["consultar_cotacao_moeda()"]
    end

    subgraph DomainInfra ["Domínio & Infraestrutura (src/domain/ & src/infrastructure/)"]
        Domain["Validações, Fórmula de Score e Política de Crédito"]
        CSVRepo[("CSVRepository (FileLock + Escrita Atômica .tmp)\nclientes.csv | score_limite.csv | solicitacoes_aumento_limite.csv")]
        FXClient["ExchangeClient (TTLCache 60s)\nAwesomeAPI (Primária) + Frankfurter (Fallback)"]
    end

    ChatUI <-->|"Mensagem / Resposta Final Única"| Router
    Router -->|"!is_authenticated OU active_agent == 'triagem'"| Triage
    Router -->|"is_authenticated & active_agent == 'credito'"| Credit
    Router -->|"is_authenticated & active_agent == 'entrevista'"| Interview
    Router -->|"is_authenticated & active_agent == 'cambio'"| FX
    Router -->|"conversation_ended == True"| EndNode

    Triage -->|Usa| T_Auth & T_Route & T_End
    Credit -->|Usa| T_GetLim & T_ReqLim & T_Route & T_End
    Interview -->|Usa| T_CalcScore & T_Route & T_End
    FX -->|Usa| T_GetFX & T_Route & T_End

    T_Route -.->|"Handoff Intra-Turno (Mesmo Invoke)"| Credit & Interview & FX
    T_End --> EndNode

    T_Auth & T_GetLim & T_ReqLim & T_CalcScore --> Domain --> CSVRepo
    T_GetFX --> Domain --> FXClient
```

### 2.2 Responsabilidades dos 4 Agentes Especializados

| Agente (`active_agent`) | Responsabilidades e Escopo | Ferramentas Vinculadas (`bind_tools`) |
| :--- | :--- | :--- |
| **1. Triagem** (`triagem`) | Recepciona o cliente, coleta CPF e data de nascimento, autentica na base `clientes.csv` (controlando até 3 tentativas), identifica a necessidade inicial e redireciona invisivelmente. | `autenticar_cliente`, `transferir_atendimento`, `encerrar_atendimento` |
| **2. Crédito** (`credito`) | Consulta limite vigente em `clientes.csv`, registra pedidos formais de aumento em `solicitacoes_aumento_limite.csv`, avalia elegibilidade contra `score_limite.csv`, atualiza limite aprovado e oferece entrevista financeira em caso de rejeição. | `consultar_limite_credito`, `solicitar_aumento_limite`, `transferir_atendimento`, `encerrar_atendimento` |
| **3. Entrevista de Crédito** (`entrevista`) | Conduz entrevista estruturada e empática (uma pergunta por vez) coletando 5 variáveis financeiras, aciona o recálculo determinístico do score, persiste em `clientes.csv` e devolve o fluxo automaticamente para `credito` reavaliar o limite. | `processar_entrevista_score`, `transferir_atendimento`, `encerrar_atendimento` |
| **4. Câmbio** (`cambio`) | Consulta cotações comerciais em tempo real de moedas estrangeiras (`USD`, `EUR`, `GBP`, `ARS`, `JPY`, `CHF`, `CAD`, `BTC`, etc.) frente ao Real (`BRL`), apresenta valores/variação e oferece encerramento cordial. | `consultar_cotacao_moeda`, `transferir_atendimento`, `encerrar_atendimento` |

### 2.3 Como Funciona o Redirecionamento Implícito (*Seamless Handoff*)
O redirecionamento invisível é implementado combinando três mecanismos no LangGraph (`src/agents/nodes.py` e `src/tools/common_tools.py`):
1. **Roteamento Intra-Turno com `Command(goto=..., update=...)`:** Quando um agente identifica que a demanda pertence a outra especialidade (ou após autenticar/concluir entrevista), ele invoca `transferir_atendimento(destino=...)`. A ferramenta retorna um objeto `Command(goto=f"agente_{destino}", update={"active_agent": destino, ...})`. O LangGraph aciona imediatamente o nó do agente de destino **dentro do mesmo `graph.invoke()`**, de modo que o agente de destino executa suas ferramentas e formula a resposta final única para o usuário.
2. **Persistência do Agente Ativo entre Turnos (`entry_router`):** A cada nova mensagem enviada pelo cliente na interface, o nó `entry_router` inspeciona `state["active_agent"]` e `state["is_authenticated"]`, encaminhando a mensagem diretamente ao agente que detém a conversa (sem passar novamente pela Triagem após autenticado).
3. **Filtragem de Mensagens Intermediárias:** O helper `processar_mensagem_usuario()` em `src/agents/graph.py` extrai exclusivamente a última `AIMessage` textual destinada ao cliente, ocultando `ToolMessage`s e chamadas intermediárias de transição.

### 2.4 Manipulação Atômica e Concorrente dos Arquivos CSV
Para evitar corrupção de arquivos, condições de corrida (*race conditions*) ou perda de zeros à esquerda em CPFs (`src/infrastructure/csv_repository.py`):
- **Locking por Arquivo:** Toda leitura e escrita adquire um lock exclusivo via `filelock.FileLock` (`clientes.csv.lock`, `score_limite.csv.lock`, `solicitacoes_aumento_limite.csv.lock`) com timeout configurável (padrão `5.0s`).
- **Escrita Atômica (`Atomic Replace`):** As atualizações nunca sobrescrevem o CSV diretamente no lugar. Os dados atualizados são gravados em um arquivo temporário lateral (`.csv.tmp`), sincronizados no disco via `f.flush()` + `os.fsync(f.fileno())` e substituídos atomicamente no sistema de arquivos com `os.replace(tmp_path, csv_path)`.
- **Tipagem Estrita de CPF:** O módulo nativo `csv.DictReader` / `csv.DictWriter` é utilizado com validação Pydantic `@field_validator` que exige `str` com regex `^\d{11}$`, garantindo que CPFs iniciados por `0` (ex.: `01928374650`) jamais sejam convertidos em inteiros.

---

## 3. Funcionalidades Implementadas

### 3.1 Autenticação com Barreira de Segurança e Regra de 3 Tentativas
- **Barreira Inviolável:** O `entry_router` e a ferramenta `transferir_atendimento` bloqueiam qualquer acesso aos agentes de Crédito, Entrevista ou Câmbio enquanto `is_authenticated == False`.
- **Separação entre Erro de Formato e Falha de Credencial:**
  - *Erro Sintático (ex.: CPF com menos de 11 dígitos ou data inexistente como `31/02/1990`):* Detectado por `src/domain/validators.py`, retorna orientação amigável de correção **sem incrementar** `auth_attempts`.
  - *Falha Semântica (CPF não encontrado ou data de nascimento divergente):* Incrementa `auth_attempts`. Nas tentativas 1 e 2, informa quantas tentativas restam; na **3ª falha consecutiva** (`auth_attempts == 3`), marca `conversation_ended = True` (`end_reason = "max_tentativas_auth"`) e encerra o atendimento cordialmente.

### 3.2 Consulta e Solicitação Formal de Aumento de Limite
- Consulta dados sempre frescos de `data/clientes.csv`.
- Ao solicitar aumento (`solicitar_aumento_limite`):
  1. Valida se `novo_limite_solicitado > limite_atual` (rejeitando valores menores ou iguais sem sujar o CSV).
  2. Cria o registro em `data/solicitacoes_aumento_limite.csv` inicialmente com `status_pedido = 'pendente'` e timestamp ISO 8601 (`YYYY-MM-DDTHH:MM:SS.ffffff-03:00`).
  3. Consulta a faixa correspondente ao score atual do cliente em `data/score_limite.csv`:
     - `0 a 299` → até **R$ 1.000,00**
     - `300 a 499` → até **R$ 2.500,00**
     - `500 a 699` → até **R$ 5.000,00**
     - `700 a 849` → até **R$ 12.000,00**
     - `850 a 1000` → até **R$ 30.000,00**
  4. Atualiza atomicamente o pedido em `solicitacoes_aumento_limite.csv` para `'aprovado'` (se `novo_limite_solicitado <= limite_maximo_permitido`) ou `'rejeitado'`.
  5. Em caso de aprovação, atualiza imediatamente `limite_atual` em `data/clientes.csv`. Em caso de rejeição, armazena `pending_limit_request` no estado da sessão e oferece a Entrevista de Crédito.

### 3.3 Entrevista Financeira e Cálculo Determinístico de Score
Coleta conversacionalmente 5 indicadores financeiros e aplica a fórmula ponderada exata em `src/domain/score_calculator.py`:

$$\text{score} = \text{clamp}_{[0, 1000]}\left(\text{round}\left(\left(\frac{\text{renda\_mensal}}{\text{despesas} + 1}\right) \times 30 + P_{\text{emprego}} + P_{\text{dependentes}} + P_{\text{dívidas}}\right)\right)$$

- **Pesos de Emprego ($P_{\text{emprego}}$):** `"formal"`: `+300` | `"autônomo"` (ou `"autonomo"`): `+200` | `"desempregado"`: `0`
- **Pesos de Dependentes ($P_{\text{dependentes}}$):** `0`: `+100` | `1`: `+80` | `2`: `+60` | `3+` (qualquer inteiro $\ge 3$): `+30`
- **Pesos de Dívidas ($P_{\text{dívidas}}$):** `"sim"`: `-100` | `"não"` (ou `"nao"`): `+100`
- Persiste o novo score em `data/clientes.csv` e executa handoff automático de volta para o Agente de Crédito reavaliar o limite pleiteado no mesmo turno.

### 3.4 Cotação de Moedas em Tempo Real com Fallback e Cache
- Normaliza nomes em português (`dólar`, `euro`, `libra`, `peso argentino`, `iene`, `franco suíço`, `dólar canadense`, `yuan`, `bitcoin`, etc.) para códigos ISO 4217.
- Consulta primária via **AwesomeAPI** (`GET https://economia.awesomeapi.com.br/json/last/{MOEDA}-BRL`) com timeout de `4.0s` e retry automático (`tenacity`).
- Fallback transparente para **Frankfurter API / BCE** (`GET https://api.frankfurter.app/latest?from={MOEDA}&to=BRL`) em caso de erro HTTP/rede.
- Cache em memória de 60 segundos (`cachetools.TTLCache`) para evitar *rate limiting*.

### 3.5 Encerramento Global
- Todos os 4 agentes possuem a ferramenta `encerrar_atendimento`, acionada imediatamente sempre que o usuário solicita encerrar a conversa, além do botão dedicado **🛑 Encerrar Conversa** na interface Streamlit.

---

## 4. Desafios Enfrentados e Como Foram Resolvidos

1. **Transições Intra-Turno Sem Respostas Duplicadas ou Exposição de Agentes:**
   - *Desafio:* Fazer com que a transição `Triagem -> Crédito` ou `Entrevista -> Crédito` acontecesse sem exigir que o cliente enviasse uma mensagem extra ("Ok, pode continuar") e sem que o modelo dissesse "Vou te transferir".
   - *Solução:* Uso de `Command(goto=..., update=...)` nos nós de ferramentas do LangGraph aliado a um executor sequencial (`execute_agent_tools` em `src/agents/nodes.py`) que acumula mutações de estado quando o LLM emite múltiplas `tool_calls` no mesmo passo (ex.: `processar_entrevista_score` + `transferir_atendimento`) e desvia imediatamente para o agente de destino no mesmo ciclo.
2. **Manutenção da Validade de `ToolMessage` entre Provedores LLM (Gemini, Groq, OpenAI):**
   - *Desafio:* APIs como Google Gemini e OpenAI exigem que toda `AIMessage` contendo `tool_calls` seja imediatamente sucedida por objetos `ToolMessage` contendo exatamente os mesmos `tool_call_id`s, inclusive durante um `Command(goto=...)`.
   - *Solução:* Injeção explícita de `Annotated[str, InjectedToolCallId]` em todas as `@tool`s, garantindo que todo `Command` retorne a `ToolMessage` correspondente dentro de `update={"messages": [ToolMessage(...)]}`.
3. **Preservação de Zeros à Esquerda em CPFs e Colisão de Timestamps em CSV:**
   - *Desafio:* Leitores CSV que inferem tipos numéricos convertem `"01928374650"` para `1928374650` (10 dígitos), quebrando a autenticação. Além disso, duas solicitações de limite em sequência rápida (ex.: teste automatizado rodando em milissegundos) podiam colidir na chave `(cpf_cliente, data_hora_solicitacao)` se o timestamp tivesse resolução apenas de segundos.
   - *Solução:* Leitura e escrita estritamente como `str` via `csv.DictReader`/`DictWriter`, validação Pydantic de 11 caracteres e geração de timestamps ISO 8601 com resolução de microssegundos (`timespec="microseconds"`).

---

## 5. Escolhas Técnicas e Justificativas

| Componente | Tecnologia Escolhida | Justificativa Técnica |
| :--- | :--- | :--- |
| **Orquestração Multiagente** | **LangGraph (`StateGraph` + `Command` + `MemorySaver`)** | Permite modelar máquinas de estado conversacionais com controle determinístico sobre roteamento intra-turno (`Command(goto=...)`), barreira de autenticação no `entry_router` e memória isolada por `thread_id`. |
| **LLM & Abstração** | **Google Gemini (`gemini-3.5-flash-lite`) + Suporte Groq/OpenAI** | O Gemini Flash oferece excelente aderência a *tool calling* e baixa latência em português. A fábrica `llm_factory.py` respeita qualquer modelo configurado em `LLM_MODEL` e permite chavear para Groq (`llama-3.3-70b-versatile`) ou OpenAI (`gpt-4o-mini`) via `.env` sem alterar código. |
| **Validação e Contratos** | **Pydantic v2 + `pydantic-settings`** | Garante tipagem forte em todas as entidades de domínio (`Cliente`, `FaixaScore`, `SolicitacaoAumentoLimite`, `CotacaoMoeda`) e carregamento seguro de variáveis de ambiente. |
| **Persistência Concorrente** | **`csv` nativo + `filelock` + `os.replace`** | Elimina dependências pesadas de banco de dados mantendo conformidade com o requisito de arquivos CSV, enquanto previne corrupção de dados em acessos simultâneos. |
| **Integração de Câmbio** | **`httpx` + `tenacity` + `cachetools` (AwesomeAPI + Frankfurter)** | Duas APIs REST financeiras gratuitas e sem necessidade de chave (primária + fallback automático), evitando a latência e imprecisão de fazer *scraping* de buscas web para cotações. |
| **Interface de Usuário** | **Streamlit (`app.py`)** | Entrega uma interface de chat limpa e reativa para o cliente final com avatar unificado, enquanto disponibiliza um **Painel Técnico do Avaliador** expansível na barra lateral para inspeção do estado interno em tempo real. |

---

## 6. Tutorial de Execução e Testes

### 6.1 Pré-requisitos
- **Python 3.11+** instalado.
- Uma chave de API do **Google Gemini** (`GOOGLE_API_KEY` — gratuita no Google AI Studio), ou opcionalmente **Groq** (`GROQ_API_KEY`) / **OpenAI** (`OPENAI_API_KEY`).

### 6.2 Passo a Passo de Instalação

```bash
# 1. Clone o repositório e acesse a pasta do projeto
git clone https://github.com/WandersonFontes/desafio_omie.git
cd desafio_omie

# 2. Crie e ative o ambiente virtual Python (.venv)
python3 -m venv .venv
source .venv/bin/activate   # No Windows: .venv\Scripts\activate

# 3. Instale as dependências
pip install -r requirements.txt

# 4. Configure as variáveis de ambiente
cp .env.example .env
```

Edite o arquivo `.env` e preencha sua chave de API (ou cole-a diretamente na barra lateral da interface Streamlit ao abrir o app):

```ini
LLM_PROVIDER=gemini
LLM_MODEL=gemini-3.5-flash-lite
LLM_TEMPERATURE=0.1

GOOGLE_API_KEY=sua_chave_gemini_aqui
```

### 6.3 Executando a Aplicação Web (Streamlit)

```bash
streamlit run app.py
```
O navegador abrirá automaticamente em `http://localhost:8501`.

> **Dica para o Avaliador:** Na barra lateral esquerda da interface, clique em **`🔍 Painel Técnico (Avaliador / Debug)`** para visualizar em tempo real o status de autenticação, o agente especialista ativo em background, o score/limite atualizados e a tabela de clientes de teste. Caso ainda não tenha configurado o `.env`, você também pode colar sua API Key diretamente no campo seguro da barra lateral!

### 6.4 Executando a Suíte Automatizada de Testes e Linter

A suíte conta com **118 testes automatizados** (unitários e de integração do grafo/tools) que executam 100% offline utilizando fixtures isoladas em `tmp_path` e mocks HTTP (`respx`), sem modificar os arquivos reais da pasta `data/`:

```bash
# Executar todos os testes (unitários + integração)
pytest -v

# Executar apenas testes unitários de domínio e infraestrutura
pytest tests/unit -v

# Executar apenas testes de integração de tools e handoffs do grafo LangGraph
pytest tests/integration -v

# Verificar qualidade e formatação de código com Ruff
ruff check .
```

### 6.5 Massas de Dados para Teste (`data/clientes.csv`)

| Cliente | CPF (com ou sem máscara) | Data de Nascimento | Score Inicial | Limite Atual | Teto da Faixa Atual (`score_limite.csv`) | Cenário Recomendado |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Ana Beatriz Souza** | `123.456.789-01` (`12345678901`) | `15/05/1990` (`1990-05-15`) | `420` | R$ 2.000,00 | R$ 2.500,00 (Faixa 300–499) | **Jornada Completa:** Pedir R$ 4.500 (rejeitado) → Fazer entrevista → Subir score para 600 → Aprovar R$ 4.500! |
| **Bruno Henrique Lima** | `234.567.890-12` (`23456789012`) | `20/10/1985` (`1985-10-20`) | `760` | R$ 7.500,00 | R$ 12.000,00 (Faixa 700–849) | **Aprovação Direta:** Pedir aumento para R$ 10.000,00 e aprovar de imediato. |
| **Carla Mendes Rocha** | `345.678.901-23` (`34567890123`) | `08/01/1995` (`1995-01-08`) | `250` | R$ 800,00 | R$ 1.000,00 (Faixa 0–299) | **Score Baixo:** Testar limites iniciais e recusa de entrevista. |
| **Diego Alves Ferreira** | `019.283.746-50` (`01928374650`) | `30/12/1978` (`1978-12-30`) | `890` | R$ 15.000,00 | R$ 30.000,00 (Faixa 850–1000) | **CPF com Zero à Esquerda + Alta Renda:** Testar preservação do `0` inicial e limite até R$ 30.000. |

### 6.6 Roteiro Rápido de Demonstração Ponta a Ponta (3 Minutos)

Copie e envie as mensagens abaixo no chat para validar todos os requisitos do desafio em uma única sessão com a cliente **Ana Beatriz Souza**:

1. **Você:** `Oi, quero aumentar meu limite de crédito para R$ 4.500,00.`
   - *Comportamento esperado:* O assistente acolhe o pedido e solicita CPF e data de nascimento antes de prosseguir (Barreira de Autenticação).
2. **Você:** `Meu CPF é 123.456.789-01 e nasci em 15/05/1991.` *(Data errada propositalmente)*
   - *Comportamento esperado:* Informa educadamente que os dados não conferem e que restam 2 tentativas *(nota: erros puramente sintáticos de digitação, como CPF sem 11 dígitos ou data inexistente como `31/02`, apenas orientam a correção do formato sem consumir as 3 tentativas de segurança; credenciais não localizadas em `clientes.csv` consomem tentativa e encerram na 3ª falha consecutiva)*.
3. **Você:** `Desculpe, nasci em 15/05/1990, CPF 123.456.789-01.`
   - *Comportamento esperado (Handoff invisível Triagem → Crédito no mesmo turno):* Autentica Ana Beatriz, analisa imediatamente o pedido de R$ 4.500,00, grava `'rejeitado'` em `data/solicitacoes_aumento_limite.csv` (pois o score 420 permite até R$ 2.500,00) e oferece uma atualização financeira rápida (entrevista de crédito).
4. **Você:** `Sim, quero fazer a atualização financeira!`
   - *Comportamento esperado (Handoff invisível Crédito → Entrevista):* Inicia a entrevista fazendo **uma pergunta por vez** (começando pela renda mensal).
5. **Você (responda conforme as perguntas do assistente):**
   - Renda mensal: `R$ 8.000,00`
   - Ocupação: `Trabalho formal (CLT)`
   - Despesas fixas mensais: `R$ 2.000,00`
   - Número de dependentes: `1 dependente`
   - Possui dívidas ativas: `Não possuo dívidas`
   - *Comportamento esperado (Cálculo Determinístico + Handoff invisível Entrevista → Crédito no mesmo turno):* Calcula o novo score (`600`), atualiza `data/clientes.csv`, reavalia o pedido de R$ 4.500,00 (agora dentro do teto de R$ 5.000,00 da faixa 500–699), registra `'aprovado'` em `data/solicitacoes_aumento_limite.csv`, atualiza o limite de Ana Beatriz para `4500.00` em `data/clientes.csv` e parabeniza pelo novo limite aprovado!
6. **Você:** `Excelente! Aproveitando, qual é a cotação do dólar e do euro hoje?`
   - *Comportamento esperado (Handoff invisível Crédito → Câmbio):* Consulta a API em tempo real, apresenta as cotações comerciais em Reais (`BRL`) e pergunta se pode encerrar o atendimento.
7. **Você:** `Era só isso, muito obrigado! Pode encerrar.`
   - *Comportamento esperado:* Chama `encerrar_atendimento`, despede-se cordialmente e bloqueia o campo de digitação exibindo o banner de atendimento finalizado.
