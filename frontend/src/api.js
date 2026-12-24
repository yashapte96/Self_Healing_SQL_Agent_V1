const BASE = '/api'

async function req(path, options = {}) {
  const res = await fetch(BASE + path, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
  })
  const data = await res.json().catch(() => ({}))
  if (!res.ok) {
    throw new Error(data.detail || `Request failed (${res.status})`)
  }
  return data
}

export const api = {
  health: () => req('/health'),
  listChats: () => req('/chats'),
  newChat: () => req('/chats', { method: 'POST' }),
  getChat: (id) => req(`/chats/${id}`),
  deleteChat: (id) => req(`/chats/${id}`, { method: 'DELETE' }),
  ask: (id, payload) =>
    req(`/chats/${id}/ask`, { method: 'POST', body: JSON.stringify(payload) }),
  confirm: (id, payload) =>
    req(`/chats/${id}/confirm`, { method: 'POST', body: JSON.stringify(payload) }),
  discard: (id) => req(`/chats/${id}/discard`, { method: 'POST' }),
  testConnection: (db_spec) =>
    req('/test-connection', { method: 'POST', body: JSON.stringify({ db_spec }) }),
  schema: (db_spec) =>
    req(`/schema?db_spec=${encodeURIComponent(db_spec || '')}`),
}
