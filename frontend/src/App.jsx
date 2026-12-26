import { useEffect, useRef, useState } from 'react'
import { api } from './api.js'

const SUGGESTIONS = [
  'Show the top 5 customers by purchase value',
  'How many support tickets are still open?',
  'Show products grouped by category',
]

function prettySql(sql) {
  if (!sql) return ''
  // light formatting: newline before major clauses, after top-level commas
  let out = sql
    .replace(/\b(FROM|WHERE|GROUP BY|ORDER BY|HAVING|LIMIT|UNION|INSERT INTO|UPDATE|DELETE FROM|VALUES|CREATE TABLE)\b/gi, '\n$1')
    .replace(/,\s*(?=[A-Z_a-z\[\(])/g, ',\n  ')
    .replace(/;\s*/g, ';\n')
  return out.trim()
}

function Turn({ turn }) {
  const status = turn.status || 'success'
  return (
    <div className="turn">
      <div className="bubble user">{turn.question}</div>
      <div className="bubble assistant">
        {status === 'success' && turn.summary && (
          <div className="summary">{turn.summary}</div>
        )}
        {status === 'pending_write' && (
          <div className="notice warn">Write request awaiting confirmation.</div>
        )}
        {status !== 'success' && status !== 'pending_write' && (
          <div className="notice error">{turn.note || `Query failed (${status})`}</div>
        )}
        {turn.sql && <pre className="sql"><code>{prettySql(turn.sql)}</code></pre>}
        <div className="meta">{turn.row_count ?? 0} row(s)</div>
      </div>
    </div>
  )
}

function LiveState({ state, latency }) {
  if (!state) return null
  const attempts = state.attempt_history || []
  const status = state.execution_status
  const results = state.query_results
  return (
    <div className="turn live">
      <div className="bubble assistant">
        <div className="metrics">
          <span>provider: <b>{state.provider_used || '-'}</b></span>
          <span>model: <b>{(state.model_used || '-').slice(0, 30)}</b></span>
          <span>attempts: <b>{attempts.length}</b></span>
          <span>latency: <b>{latency?.toFixed(2)}s</b></span>
          <span>rows: <b>{results?.row_count ?? '-'}</b></span>
        </div>
        {state.healed && <div className="notice ok">Self-healing occurred.</div>}
        {status === 'success' && !state.healed && (
          <div className="notice info">Solved on first attempt.</div>
        )}
        {state.result_summary && <div className="summary">{state.result_summary}</div>}
        {state.verification?.verdict === 'fail' && (
          <div className="notice warn">Semantic check flagged: {state.verification.explanation}</div>
        )}
        {state.generated_sql && (
          <details open>
            <summary>Generated SQL</summary>
            <pre className="sql"><code>{prettySql(state.generated_sql)}</code></pre>
          </details>
        )}
        {state.reasoning && (
          <details>
            <summary>Agent reasoning</summary>
            <div className="reasoning">{state.reasoning}</div>
          </details>
        )}
        {status === 'success' && results && !results.write && results.sections && (
          <div className="results">
            <h4>Results ({results.row_count} rows{results.truncated ? ', truncated' : ''})</h4>
            {results.sections.map((s, i) => (
              <div key={i} className="section-result">
                <div className="section-label">Query {i + 1} — {s.row_count} row(s)</div>
                {s.sql && <pre className="sql"><code>{prettySql(s.sql)}</code></pre>}
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>{s.columns.map(c => <th key={c}>{c}</th>)}</tr>
                    </thead>
                    <tbody>
                      {s.rows.map((row, ri) => (
                        <tr key={ri}>{row.map((cell, ci) => <td key={ci}>{String(cell ?? '')}</td>)}</tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            ))}
          </div>
        )}
        {status === 'success' && results && !results.write && !results.sections && (
          <div className="results">
            <h4>Results ({results.row_count} rows{results.truncated ? ', truncated' : ''})</h4>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>{results.columns.map(c => <th key={c}>{c}</th>)}</tr>
                </thead>
                <tbody>
                  {results.rows.map((row, i) => (
                    <tr key={i}>{row.map((cell, j) => <td key={j}>{String(cell ?? '')}</td>)}</tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
        {status === 'success' && results?.write && (
          <div className="notice ok">Write executed — {results.row_count} row(s) affected.</div>
        )}
        {status === 'security_violation' && (
          <div className="notice error">Blocked by security policy: {state.error_message}</div>
        )}
        {status === 'pending_write' && (
          <div className="notice warn">The agent proposed a write/admin statement on a whitelisted target. Confirm below.</div>
        )}
        {status && !['success', 'pending_write', 'security_violation'].includes(status) && (
          <div className="notice error">Query failed after retries: {state.error_message}</div>
        )}
        {attempts.length > 0 && (
          <details>
            <summary>Attempt history ({attempts.length})</summary>
            {attempts.map(a => (
              <div key={a.attempt} className="attempt">
                <div className="attempt-head">Attempt {a.attempt} — {a.provider} / {a.model}</div>
                {a.sql && <pre className="sql"><code>{prettySql(a.sql)}</code></pre>}
                {a.error && <div className="notice error">{a.error}</div>}
                {a.row_count != null && !a.error && <div className="meta">OK — {a.row_count} row(s)</div>}
              </div>
            ))}
          </details>
        )}
      </div>
    </div>
  )
}

function SchemaExplorer({ dbSpec }) {
  const [data, setData] = useState(null)
  const [error, setError] = useState(null)
  const [picked, setPicked] = useState(null)
  const [tick, setTick] = useState(0)

  useEffect(() => {
    let alive = true
    api.schema(dbSpec)
      .then(d => { if (alive) { setData(d); setError(null) } })
      .catch(e => { if (alive) setError(e.message) })
    return () => { alive = false }
  }, [dbSpec, tick])

  const tables = data?.tables || {}
  const names = Object.keys(tables)
  const current = picked && tables[picked] ? picked : names[0]
  const info = current ? tables[current] : null

  return (
    <div className="panel">
      <div className="panel-head">
        <h3>Database explorer</h3>
        <button className="ghost" onClick={() => setTick(t => t + 1)}>↻</button>
      </div>
      {error && <div className="notice error">{error}</div>}
      {!error && data && (
        <>
          <div className="meta">{names.length} table(s) — {data.dialect}</div>
          {names.length > 0 && (
            <>
              <select value={current} onChange={e => setPicked(e.target.value)}>
                {names.map(n => <option key={n} value={n}>{n}</option>)}
              </select>
              <table className="schema-table">
                <thead><tr><th>column</th><th>type</th><th>pk</th></tr></thead>
                <tbody>
                  {info.columns.map(c => (
                    <tr key={c.name}>
                      <td>{c.name}</td><td>{c.type}</td><td>{c.pk}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {info.foreign_keys && <div className="meta">FKs: {info.foreign_keys}</div>}
            </>
          )}
        </>
      )}
    </div>
  )
}

export default function App() {
  const [chats, setChats] = useState([])
  const [chat, setChat] = useState(null)
  const [provider, setProvider] = useState('auto')
  const [dbSpec, setDbSpec] = useState('data/enterprise.db')
  const [allowWrites, setAllowWrites] = useState(false)
  const [maxRetries, setMaxRetries] = useState(3)
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const [live, setLive] = useState(null)       // {state, latency}
  const [connTest, setConnTest] = useState(null)
  const [theme, setTheme] = useState(
    () => document.documentElement.dataset.theme || 'light')
  const bottomRef = useRef(null)

  const toggleTheme = () => {
    const next = theme === 'dark' ? 'light' : 'dark'
    setTheme(next)
    document.documentElement.dataset.theme = next
    localStorage.setItem('theme', next)
  }

  const refreshChats = () => api.listChats().then(setChats).catch(() => {})

  useEffect(() => { refreshChats() }, [])
  useEffect(() => {
    if (chat?.id) api.getChat(chat.id).then(setChat).catch(() => {})
  }, [chat?.id])
  useEffect(() => { bottomRef.current?.scrollIntoView({ behavior: 'smooth' }) },
    [chat?.turns?.length, live])

  const openChat = async (id) => {
    setLive(null)
    const c = await api.getChat(id)
    setChat(c)
  }

  const newChat = async () => {
    setLive(null)
    const c = await api.newChat()
    setChat(c)
    refreshChats()
  }

  const removeChat = async (id) => {
    await api.deleteChat(id)
    if (chat?.id === id) setChat(null)
    refreshChats()
  }

  const ask = async (question) => {
    if (!question.trim() || busy) return
    setInput('')
    setBusy(true)
    setLive(null)
    try {
      let id = chat?.id
      if (!id) {
        const c = await api.newChat()
        id = c.id
        setChat(c)
      }
      const { state, chat: updated } = await api.ask(id, {
        question, db_spec: dbSpec, provider, allow_writes: allowWrites,
        max_retries: maxRetries,
      })
      setChat(updated)
      setLive({ state, latency: state._latency })
      refreshChats()
    } catch (e) {
      alert(e.message)
    } finally {
      setBusy(false)
    }
  }

  const confirmWrite = async () => {
    setBusy(true)
    try {
      const { chat: updated } = await api.confirm(chat.id, {
        db_spec: dbSpec, provider, allow_writes: allowWrites,
        max_retries: maxRetries,
      })
      setChat(updated)
      setLive(null)
      refreshChats()
    } catch (e) {
      alert(e.message)
    } finally {
      setBusy(false)
    }
  }

  const discardWrite = async () => {
    const { chat: updated } = await api.discard(chat.id)
    setChat(updated)
    setLive(null)
  }

  const testConn = async () => {
    setConnTest(null)
    const r = await api.testConnection(dbSpec)
    setConnTest(r)
  }

  const pending = chat?.last_state?.execution_status === 'pending_write'
    ? chat.last_state : null

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="sidebar-top">
          <h1>Self-Healing SQL Agent</h1>
          <button className="ghost theme-btn" onClick={toggleTheme}
            title={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}>
            {theme === 'dark' ? '☀️' : '🌙'}
          </button>
        </div>
        <button className="primary block" onClick={newChat}>+ New chat</button>
        <div className="section-label">Recent</div>
        <div className="chat-list">
          {chats.map(c => (
            <div key={c.id} className={`chat-item ${chat?.id === c.id ? 'active' : ''}`}>
              <button className="chat-link" onClick={() => openChat(c.id)}>
                {c.title}
              </button>
              <button className="icon-btn" title="Delete"
                onClick={() => removeChat(c.id)}>×</button>
            </div>
          ))}
          {chats.length === 0 && <div className="meta">No chats yet</div>}
        </div>

        <div className="section-label">Configuration</div>
        <label>Provider</label>
        <select value={provider} onChange={e => setProvider(e.target.value)}>
          <option value="auto">auto</option>
          <option value="groq">groq</option>
          <option value="huggingface">huggingface</option>
          <option value="gemini">gemini</option>
        </select>
        <label>Database (path or connection string)</label>
        <input value={dbSpec} onChange={e => setDbSpec(e.target.value)}
          placeholder="data/enterprise.db or Provider=SQLOLEDB.1;..." />
        <button className="ghost block" onClick={testConn}>Test connection</button>
        {connTest && (
          <div className={connTest.ok ? 'notice ok' : 'notice error'}>
            {connTest.message}
          </div>
        )}
        <label>Max healing retries: {maxRetries}</label>
        <input type="range" min="0" max="3" value={maxRetries}
          onChange={e => setMaxRetries(Number(e.target.value))} />
        <label className="check">
          <input type="checkbox" checked={allowWrites}
            onChange={e => setAllowWrites(e.target.checked)} />
          Allow writes on this database
        </label>

        {chat?.stats && (
          <>
            <div className="section-label">Stats</div>
            <div className="stats-grid">
              <div><b>{chat.stats.queries}</b><span>queries</span></div>
              <div><b>{chat.stats.healed}</b><span>healed</span></div>
              <div><b>{chat.stats.fails}</b><span>fails</span></div>
              <div>
                <b>{chat.stats.queries
                  ? (chat.stats.latency_total / chat.stats.queries).toFixed(2) + 's'
                  : '-'}</b>
                <span>avg latency</span>
              </div>
            </div>
          </>
        )}
      </aside>

      <main className="main">
        <div className="chat-scroll">
          {!chat?.turns?.length && !live && (
            <div className="empty">
              <h2>Ask anything about your data</h2>
              <p>Natural language → SQL → guarded execution → self-healing</p>
              <div className="suggestions">
                {SUGGESTIONS.map(s => (
                  <button key={s} className="suggestion"
                    onClick={() => ask(s)}>{s}</button>
                ))}
              </div>
            </div>
          )}
          {chat?.turns?.map(t => <Turn key={t.id} turn={t} />)}
          {live && <LiveState state={live.state} latency={live.latency} />}
          <div ref={bottomRef} />
        </div>

        {pending && (
          <div className="pending-bar">
            <div>
              <b>Approval needed</b> — write/admin statement on a whitelisted target:
              <pre className="sql"><code>{prettySql(pending.pending_write?.sql)}</code></pre>
            </div>
            <div className="pending-actions">
              <button className="primary" disabled={busy} onClick={confirmWrite}>
                Confirm &amp; execute
              </button>
              <button disabled={busy} onClick={discardWrite}>Discard</button>
            </div>
          </div>
        )}

        <form className="composer" onSubmit={e => { e.preventDefault(); ask(input) }}>
          <input
            value={input}
            onChange={e => setInput(e.target.value)}
            placeholder="Ask about your data…"
            disabled={busy}
          />
          <button className="primary" type="submit" disabled={busy || !input.trim()}>
            {busy ? 'Running…' : 'Send'}
          </button>
        </form>
      </main>

      <aside className="right">
        <SchemaExplorer dbSpec={dbSpec} key={dbSpec} />
      </aside>
    </div>
  )
}
