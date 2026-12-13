import React, { useState } from 'react'
import { Cell, Pie, PieChart, ResponsiveContainer, Tooltip } from 'recharts'
import { apiClient } from '../api/client'
import { REQUIRED_FEATURE_COLUMNS } from '../data/presets'

const TIER_COLORS = {
  'Low Risk': '#16a34a',
  'Moderate Risk': '#f59e0b',
  'High Risk': '#dc2626',
}

function parseCsvText(text) {
  const lines = text.trim().split(/\r?\n/).filter(Boolean)
  if (lines.length < 2) {
    throw new Error('Uploaded CSV must include a header row and at least one student row.')
  }
  const sep = lines[0].split(';').length > lines[0].split(',').length ? ';' : ','
  const headers = lines[0].split(sep).map((h) => h.trim().replace(/^"|"$/g, ''))
  const missing = REQUIRED_FEATURE_COLUMNS.filter((col) => !headers.includes(col))
  if (missing.length > 0) {
    throw new Error(`Missing required schema columns: ${missing.join(', ')}`)
  }

  const numericCols = new Set([
    'age', 'Medu', 'Fedu', 'traveltime', 'studytime', 'failures',
    'famrel', 'freetime', 'goout', 'Dalc', 'Walc', 'health', 'absences', 'G1', 'G2',
  ])

  const records = []
  for (let i = 1; i < lines.length; i += 1) {
    const vals = lines[i].split(sep).map((v) => v.trim().replace(/^"|"$/g, ''))
    const row = {}
    headers.forEach((col, idx) => {
      const raw = vals[idx] ?? ''
      if (!REQUIRED_FEATURE_COLUMNS.includes(col) && col !== 'G1' && col !== 'G2') return
      if (raw === '' || raw.toLowerCase() === 'nan' || raw.toLowerCase() === 'null') {
        if (col === 'G1' || col === 'G2') {
          row[col] = null
        } else {
          throw new Error(`Row ${i}: required column '${col}' is empty.`)
        }
      } else if (numericCols.has(col)) {
        const parsed = Number(raw)
        if (Number.isNaN(parsed)) {
          throw new Error(`Row ${i}: numeric column '${col}' has invalid value '${raw}'.`)
        }
        row[col] = parsed
      } else {
        row[col] = raw
      }
    })
    records.push(row)
  }
  return records
}

export default function BatchTab() {
  const [batchMode, setBatchMode] = useState('auto')
  const [records, setRecords] = useState(null)
  const [sourceLabel, setSourceLabel] = useState('')
  const [predictions, setPredictions] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [tierFilter, setTierFilter] = useState('ALL')

  const handleLoadTestCohort = async () => {
    setError('')
    setLoading(true)
    try {
      const res = await apiClient.getSampleTestCohort()
      setRecords(res.records)
      setSourceLabel(`Held-out unseen test cohort (test.csv, ${res.count} rows)`)
      setPredictions(null)
    } catch (err) {
      setError(err.message || 'Failed to load held-out test cohort.')
    } finally {
      setLoading(false)
    }
  }

  const handleFileUpload = (e) => {
    const file = e.target.files?.[0]
    if (!file) return
    setError('')
    const reader = new FileReader()
    reader.onload = () => {
      try {
        const parsed = parseCsvText(String(reader.result || ''))
        setRecords(parsed)
        setSourceLabel(`Uploaded CSV (${file.name}, ${parsed.length} rows)`)
        setPredictions(null)
      } catch (err) {
        setError(err.message)
      }
    }
    reader.readAsText(file)
  }

  const handleRunScreening = async () => {
    if (!records || records.length === 0) return
    setError('')
    setLoading(true)
    try {
      const payloadRows = records.slice(0, 500).map((r) => {
        if (batchMode === 'early' || batchMode === 'early_fair') {
          const copy = { ...r }
          delete copy.G1
          delete copy.G2
          return copy
        }
        return r
      })
      const out = await apiClient.predictBatch(payloadRows, batchMode === 'auto' ? null : batchMode)
      setPredictions(out.predictions)
    } catch (err) {
      setError(err.message || 'Batch screening failed.')
      setPredictions(null)
    } finally {
      setLoading(false)
    }
  }

  const downloadCsv = () => {
    if (!predictions || predictions.length === 0) return
    const cols = Object.keys(predictions[0])
    const rows = [
      cols.join(','),
      ...predictions.map((p) =>
        cols.map((c) => `"${String(p[c] ?? '').replace(/"/g, '""')}"`).join(',')
      ),
    ]
    const blob = new Blob([rows.join('\n')], { type: 'text/csv;charset=utf-8;' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = 'batch_academic_risk_predictions.csv'
    a.click()
    URL.revokeObjectURL(url)
  }

  const tierData = predictions
    ? ['Low Risk', 'Moderate Risk', 'High Risk'].map((name) => ({
        name,
        value: predictions.filter((p) => p.risk_tier === name).length,
      }))
    : []

  const filteredRows = predictions
    ? [...predictions]
        .filter((p) => tierFilter === 'ALL' || p.risk_tier === tierFilter)
        .sort((a, b) => b.at_risk_probability - a.at_risk_probability)
    : []

  return (
    <div>
      <h2 className="section-heading">Batch Cohort Academic Risk Screening</h2>

      <div className="card" style={{ marginBottom: 18 }}>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 12, alignItems: 'end' }}>
          <div className="field-group" style={{ minWidth: 230 }}>
            <label>Inference Mode</label>
            <select value={batchMode} onChange={(e) => setBatchMode(e.target.value)}>
              <option value="auto">Auto (Homogeneous Batch)</option>
              <option value="early">early (Early-Intervention ANN)</option>
              <option value="early_fair">early_fair (Fairness-Ablated ANN)</option>
              <option value="trajectory">trajectory (Mid-Year LSTM)</option>
            </select>
          </div>

          <button type="button" className="btn btn-secondary" onClick={handleLoadTestCohort} disabled={loading}>
            Load Held-Out Test Cohort (test.csv)
          </button>

          <div className="field-group">
            <label>Or Upload Cohort CSV</label>
            <input type="file" accept=".csv" onChange={handleFileUpload} />
          </div>

          <button
            type="button"
            className="btn btn-primary"
            onClick={handleRunScreening}
            disabled={loading || !records}
          >
            {loading ? 'Scoring Cohort...' : 'Run Batch Screening'}
          </button>
        </div>

        {sourceLabel && (
          <p style={{ margin: '12px 0 0', fontSize: 13, color: 'var(--text-muted)' }}>
            Loaded source: <strong>{sourceLabel}</strong>
            {records && records.length > 500 ? ' (truncated to API max 500 records)' : ''}
          </p>
        )}
      </div>

      {error && <div className="callout callout-warn"><strong>Error:</strong> {error}</div>}

      {predictions && (
        <div className="grid-2">
          <div className="card">
            <h3 className="section-heading">Cohort Risk Tier Distribution (n={predictions.length})</h3>
            <ResponsiveContainer width="100%" height={280}>
              <PieChart>
                <Pie data={tierData} dataKey="value" nameKey="name" outerRadius={95} label>
                  {tierData.map((entry) => (
                    <Cell key={entry.name} fill={TIER_COLORS[entry.name]} />
                  ))}
                </Pie>
                <Tooltip />
              </PieChart>
            </ResponsiveContainer>
            <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', marginTop: 8 }}>
              <button type="button" className="btn btn-secondary" onClick={downloadCsv}>
                Download Predictions CSV
              </button>
            </div>
          </div>

          <div className="card">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
              <h3 className="section-heading" style={{ margin: 0 }}>Sorted Advisor Intervention Queue</h3>
              <select value={tierFilter} onChange={(e) => setTierFilter(e.target.value)} style={{ padding: '6px 10px', borderRadius: 6 }}>
                <option value="ALL">All Tiers</option>
                <option value="High Risk">High Risk</option>
                <option value="Moderate Risk">Moderate Risk</option>
                <option value="Low Risk">Low Risk</option>
              </select>
            </div>
            <div className="table-wrap" style={{ maxHeight: 340 }}>
              <table>
                <thead>
                  <tr>
                    <th>Anon. ID</th>
                    <th>Pred G3</th>
                    <th>Risk Prob</th>
                    <th>Tier</th>
                    <th>Recommended Action</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredRows.map((row, idx) => (
                    <tr key={`${row.anonymized_group_id}-${idx}`}>
                      <td><code>{row.anonymized_group_id}</code></td>
                      <td>{row.predicted_g3.toFixed(2)}</td>
                      <td>{(row.at_risk_probability * 100).toFixed(1)}%</td>
                      <td>{row.risk_tier}</td>
                      <td style={{ whiteSpace: 'normal', minWidth: 240 }}>{row.recommended_action}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
