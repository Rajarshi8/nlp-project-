const API_BASE = import.meta.env.VITE_API_BASE_URL || ''

async function requestJson(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: {
      'Content-Type': 'application/json',
      ...(options.headers || {}),
    },
    ...options,
  })

  const data = await response.json().catch(() => null)
  if (!response.ok) {
    const detail = data?.detail
    const message = Array.isArray(detail)
      ? detail.map((err) => `${err.loc?.slice(1).join('.') || 'field'}: ${err.msg}`).join('; ')
      : detail || `Request failed with HTTP ${response.status}`
    throw new Error(message)
  }
  return data
}

export const apiClient = {
  getHealth: () => requestJson('/health'),
  getModelInfo: () => requestJson('/model/info'),
  getMetrics: () => requestJson('/metrics'),
  getFairness: () => requestJson('/fairness'),
  getDatasetSummary: () => requestJson('/dataset/summary'),
  getSampleTestCohort: () => requestJson('/dataset/sample-test'),
  predictSingle: (student, mode = null) =>
    requestJson('/predict', {
      method: 'POST',
      body: JSON.stringify({ student, mode }),
    }),
  predictBatch: (students, mode = null) =>
    requestJson('/predict/batch', {
      method: 'POST',
      body: JSON.stringify({ students, mode }),
    }),
}
