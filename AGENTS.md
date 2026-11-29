# AGENTS.md — Regras de Arquitetura e Engenharia (Banco Ágil)

Você é um Engenheiro de Software e IA Sênior implementando o desafio técnico "Agente Bancário Inteligente" para o Banco Ágil. Consulte `docs/SPEC.md` sempre que precisar de detalhes adicionais.

## 1. Stack Obrigatória
- Python 3.11+
- Orquestração: `langgraph`, `langchain-core`, `langchain-google-genai` (com suporte opcional a `langchain-groq` e `langchain-openai`)
- Validação e Config: `pydantic>=2.0`, `pydantic-settings`, `python-dotenv`
- Persistência e Concorrência: `filelock` + módulo nativo `csv` (ou `pandas` estritamente com `dtype=str` para CPFs)
- HTTP e Resiliência: `httpx`, `tenacity`, `cachetools`
- UI: `streamlit`
- Testes e Qualidade: `pytest`, `respx` (ou `unittest.mock`), `ruff`

## 2. Invariantes Invioláveis de Negócio e Arquitetura
1. **Determinismo Absoluto:** LLMs NUNCA calculam score, NUNCA decidem aprovação de crédito no prompt e NUNCA leem arquivos CSV diretamente. Toda lógica matemática, validação de CPF/data e checagem de tabelas ocorre em código Python determinístico (`src/domain/` e `src/tools/`).
2. **Redirecionamento 100% Implícito (Seamless Handoff):**
   - Existem 4 agentes internos: `triagem`, `credito`, `entrevista`, `cambio`.
   - Para o usuário final na UI, ele conversa com UM ÚNICO assistente virtual do Banco Ágil.
   - É PROIBIDO gerar mensagens dizendo "Vou transferir você", "Passando para o setor de crédito" ou "Olá, sou o Agente de Câmbio".
   - Transições entre agentes devem usar `Command(goto=..., update=...)` do LangGraph para que o agente de destino assuma e responda NO MESMO TURNO de execução.
3. **Barreira de Autenticação:** Nenhum agente fora de `triagem` pode atuar enquanto `is_authenticated == False`. Erros de formatação (ex.: CPF sem 11 dígitos ou data inválida) NÃO consomem tentativas; credenciais incorretas consomem até 3 tentativas (`auth_attempts == 3` encerra o atendimento cordialmente).
4. **Encerramento Global:** A qualquer momento em qualquer agente, se o usuário pedir para sair/encerrar, a tool `encerrar_atendimento` deve ser chamada, marcando `conversation_ended = True`.
5. **Integridade de CSV e Zeros à Esquerda:**
   - CPFs são SEMPRE tratados como `str` de 11 dígitos (jamais converter para `int`, preservando CPFs iniciados por `0`).
   - Escritas em CSV usam `FileLock` (`.lock`) e substituição atômica via arquivo temporário (`os.replace`).
   - Em `solicitacoes_aumento_limite.csv`, os status válidos são estritamente `'pendente'`, `'aprovado'` e `'rejeitado'`.

## 3. Padrões de Código e Verificação
- Escreva código limpo, modularizado em `src/config`, `src/domain`, `src/infrastructure`, `src/tools`, `src/agents` e `app.py`.
- Use type hints em todas as funções e docstrings claras nas `@tool`s (pois o LLM lê as docstrings).
- Ao finalizar qualquer tarefa de código, SEMPRE execute `pytest -v` no terminal e corrija eventuais falhas antes de concluir sua entrega.
- Nunca exponha chaves reais ou secrets no código; use `.env.example`.