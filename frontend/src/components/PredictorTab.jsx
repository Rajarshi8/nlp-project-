import React, { useState } from 'react'
import { apiClient } from '../api/client'
import { DEFAULT_STUDENT, SCHEMA_OPTIONS, STUDENT_PRESETS } from '../data/presets'

const riskBadgeClass = (tier) => {
  if (tier === 'High Risk') return 'badge badge-high'
  if (tier === 'Moderate Risk') return 'badge badge-moderate'
  return 'badge badge-low'
}

export default function PredictorTab() {
  const [selectedPreset, setSelectedPreset] = useState('custom')
  const [form, setForm] = useState({ ...DEFAULT_STUDENT })
  const [includeGrades, setIncludeGrades] = useState(true)
  const [mode, setMode] = useState('auto')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)

  const handlePresetChange = (presetId) => {
    setSelectedPreset(presetId)
    const found = STUDENT_PRESETS.find((p) => p.id === presetId)
    if (found) {
      setForm({ ...found.values })
      setIncludeGrades(found.includeGrades)
      setError('')
      setResult(null)
    }
  }

  const updateField = (key, value) => {
    setForm((prev) => ({ ...prev, [key]: value }))
  }

  const handleSubmit = async (e) => {
    e.preventDefault()
    setError('')
    if (mode === 'trajectory' && !includeGrades) {
      setError('Trajectory LSTM mode requires Period 1 (G1) and Period 2 (G2) grades to be enabled.')
      return
    }

    const payload = { ...form }
    if (!includeGrades) {
      payload.G1 = null
      payload.G2 = null
    } else {
      payload.G1 = Number(payload.G1)
      payload.G2 = Number(payload.G2)
    }

    setLoading(true)
    try {
      const response = await apiClient.predictSingle(payload, mode === 'auto' ? null : mode)
      setResult(response)
    } catch (err) {
      setError(err.message || 'Prediction request failed.')
      setResult(null)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div>
      <h2 className="section-heading">Interactive Student Academic Performance Predictor</h2>

      <div className="card" style={{ marginBottom: 18 }}>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 14, alignItems: 'end', marginBottom: 16 }}>
          <div className="field-group" style={{ minWidth: 320, flex: 1 }}>
            <label htmlFor="preset-select">Load Demonstration Student Profile</label>
            <select
              id="preset-select"
              value={selectedPreset}
              onChange={(e) => handlePresetChange(e.target.value)}
            >
              {STUDENT_PRESETS.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.label}
                </option>
              ))}
            </select>
          </div>

          <div className="field-group" style={{ minWidth: 280 }}>
            <label htmlFor="mode-select">Model Variant</label>
            <select id="mode-select" value={mode} onChange={(e) => setMode(e.target.value)}>
              <option value="auto">Auto (Trajectory if G1/G2 included)</option>
              <option value="early">Early-Intervention ANN (early)</option>
              <option value="early_fair">Fairness-Ablated ANN (early_fair)</option>
              <option value="trajectory">Mid-Year Trajectory LSTM (trajectory)</option>
            </select>
          </div>
        </div>

        <form onSubmit={handleSubmit}>
          <div className="form-grid">
            <div className="field-group">
              <label>Subject</label>
              <select value={form.subject} onChange={(e) => updateField('subject', e.target.value)}>
                {SCHEMA_OPTIONS.subject.map((v) => <option key={v} value={v}>{v}</option>)}
              </select>
            </div>
            <div className="field-group">
              <label>School</label>
              <select value={form.school} onChange={(e) => updateField('school', e.target.value)}>
                {SCHEMA_OPTIONS.school.map((v) => <option key={v} value={v}>{v}</option>)}
              </select>
            </div>
            <div className="field-group">
              <label>Sex</label>
              <select value={form.sex} onChange={(e) => updateField('sex', e.target.value)}>
                {SCHEMA_OPTIONS.sex.map((v) => <option key={v} value={v}>{v}</option>)}
              </select>
            </div>
            <div className="field-group">
              <label>Age (15–22)</label>
              <input type="number" min={15} max={22} value={form.age} onChange={(e) => updateField('age', Number(e.target.value))} />
            </div>
            <div className="field-group">
              <label>Home Address (U/R)</label>
              <select value={form.address} onChange={(e) => updateField('address', e.target.value)}>
                {SCHEMA_OPTIONS.address.map((v) => <option key={v} value={v}>{v}</option>)}
              </select>
            </div>
            <div className="field-group">
              <label>Family Size</label>
              <select value={form.famsize} onChange={(e) => updateField('famsize', e.target.value)}>
                {SCHEMA_OPTIONS.famsize.map((v) => <option key={v} value={v}>{v}</option>)}
              </select>
            </div>
            <div className="field-group">
              <label>Parent Cohabitation</label>
              <select value={form.Pstatus} onChange={(e) => updateField('Pstatus', e.target.value)}>
                {SCHEMA_OPTIONS.Pstatus.map((v) => <option key={v} value={v}>{v}</option>)}
              </select>
            </div>
            <div className="field-group">
              <label>Mother Education (0–4)</label>
              <input type="number" min={0} max={4} value={form.Medu} onChange={(e) => updateField('Medu', Number(e.target.value))} />
            </div>
            <div className="field-group">
              <label>Father Education (0–4)</label>
              <input type="number" min={0} max={4} value={form.Fedu} onChange={(e) => updateField('Fedu', Number(e.target.value))} />
            </div>
            <div className="field-group">
              <label>Mother Job</label>
              <select value={form.Mjob} onChange={(e) => updateField('Mjob', e.target.value)}>
                {SCHEMA_OPTIONS.Mjob.map((v) => <option key={v} value={v}>{v}</option>)}
              </select>
            </div>
            <div className="field-group">
              <label>Father Job</label>
              <select value={form.Fjob} onChange={(e) => updateField('Fjob', e.target.value)}>
                {SCHEMA_OPTIONS.Fjob.map((v) => <option key={v} value={v}>{v}</option>)}
              </select>
            </div>
            <div className="field-group">
              <label>School Choice Reason</label>
              <select value={form.reason} onChange={(e) => updateField('reason', e.target.value)}>
                {SCHEMA_OPTIONS.reason.map((v) => <option key={v} value={v}>{v}</option>)}
              </select>
            </div>
            <div className="field-group">
              <label>Guardian</label>
              <select value={form.guardian} onChange={(e) => updateField('guardian', e.target.value)}>
                {SCHEMA_OPTIONS.guardian.map((v) => <option key={v} value={v}>{v}</option>)}
              </select>
            </div>
            <div className="field-group">
              <label>Travel Time (1–4)</label>
              <input type="number" min={1} max={4} value={form.traveltime} onChange={(e) => updateField('traveltime', Number(e.target.value))} />
            </div>
            <div className="field-group">
              <label>Study Time (1–4)</label>
              <input type="number" min={1} max={4} value={form.studytime} onChange={(e) => updateField('studytime', Number(e.target.value))} />
            </div>
            <div className="field-group">
              <label>Past Failures (0–4)</label>
              <input type="number" min={0} max={4} value={form.failures} onChange={(e) => updateField('failures', Number(e.target.value))} />
            </div>
            <div className="field-group">
              <label>Absences (0–93)</label>
              <input type="number" min={0} max={93} value={form.absences} onChange={(e) => updateField('absences', Number(e.target.value))} />
            </div>
            <div className="field-group">
              <label>School Support</label>
              <select value={form.schoolsup} onChange={(e) => updateField('schoolsup', e.target.value)}>
                {SCHEMA_OPTIONS.yesNo.map((v) => <option key={v} value={v}>{v}</option>)}
              </select>
            </div>
            <div className="field-group">
              <label>Family Support</label>
              <select value={form.famsup} onChange={(e) => updateField('famsup', e.target.value)}>
                {SCHEMA_OPTIONS.yesNo.map((v) => <option key={v} value={v}>{v}</option>)}
              </select>
            </div>
            <div className="field-group">
              <label>Paid Classes</label>
              <select value={form.paid} onChange={(e) => updateField('paid', e.target.value)}>
                {SCHEMA_OPTIONS.yesNo.map((v) => <option key={v} value={v}>{v}</option>)}
              </select>
            </div>
            <div className="field-group">
              <label>Higher Ed Aspiration</label>
              <select value={form.higher} onChange={(e) => updateField('higher', e.target.value)}>
                {SCHEMA_OPTIONS.yesNo.map((v) => <option key={v} value={v}>{v}</option>)}
              </select>
            </div>
            <div className="field-group">
              <label>Home Internet</label>
              <select value={form.internet} onChange={(e) => updateField('internet', e.target.value)}>
                {SCHEMA_OPTIONS.yesNo.map((v) => <option key={v} value={v}>{v}</option>)}
              </select>
            </div>
            <div className="field-group">
              <label>Extracurriculars</label>
              <select value={form.activities} onChange={(e) => updateField('activities', e.target.value)}>
                {SCHEMA_OPTIONS.yesNo.map((v) => <option key={v} value={v}>{v}</option>)}
              </select>
            </div>
            <div className="field-group">
              <label>Nursery School</label>
              <select value={form.nursery} onChange={(e) => updateField('nursery', e.target.value)}>
                {SCHEMA_OPTIONS.yesNo.map((v) => <option key={v} value={v}>{v}</option>)}
              </select>
            </div>
            <div className="field-group">
              <label>Romantic Relationship</label>
              <select value={form.romantic} onChange={(e) => updateField('romantic', e.target.value)}>
                {SCHEMA_OPTIONS.yesNo.map((v) => <option key={v} value={v}>{v}</option>)}
              </select>
            </div>
            <div className="field-group">
              <label>Family Relationship (1–5)</label>
              <input type="number" min={1} max={5} value={form.famrel} onChange={(e) => updateField('famrel', Number(e.target.value))} />
            </div>
            <div className="field-group">
              <label>Free Time (1–5)</label>
              <input type="number" min={1} max={5} value={form.freetime} onChange={(e) => updateField('freetime', Number(e.target.value))} />
            </div>
            <div className="field-group">
              <label>Going Out (1–5)</label>
              <input type="number" min={1} max={5} value={form.goout} onChange={(e) => updateField('goout', Number(e.target.value))} />
            </div>
            <div className="field-group">
              <label>Workday Alcohol (1–5)</label>
              <input type="number" min={1} max={5} value={form.Dalc} onChange={(e) => updateField('Dalc', Number(e.target.value))} />
            </div>
            <div className="field-group">
              <label>Weekend Alcohol (1–5)</label>
              <input type="number" min={1} max={5} value={form.Walc} onChange={(e) => updateField('Walc', Number(e.target.value))} />
            </div>
            <div className="field-group">
              <label>Health Status (1–5)</label>
              <input type="number" min={1} max={5} value={form.health} onChange={(e) => updateField('health', Number(e.target.value))} />
            </div>
          </div>

          <div style={{ marginTop: 16, paddingTop: 14, borderTop: '1px solid var(--border)' }}>
            <label style={{ display: 'inline-flex', alignItems: 'center', gap: 8, fontSize: 13.5, fontWeight: 600 }}>
              <input
                type="checkbox"
                checked={includeGrades}
                onChange={(e) => setIncludeGrades(e.target.checked)}
              />
              Include Mid-Year Period Grades (G1 &amp; G2)
            </label>

            {includeGrades && (
              <div className="form-grid" style={{ marginTop: 12, maxWidth: 440 }}>
                <div className="field-group">
                  <label>Period 1 Grade G1 (0–20)</label>
                  <input type="number" min={0} max={20} step={0.5} value={form.G1} onChange={(e) => updateField('G1', Number(e.target.value))} />
                </div>
                <div className="field-group">
                  <label>Period 2 Grade G2 (0–20)</label>
                  <input type="number" min={0} max={20} step={0.5} value={form.G2} onChange={(e) => updateField('G2', Number(e.target.value))} />
                </div>
              </div>
            )}
          </div>

          <div style={{ marginTop: 18 }}>
            <button type="submit" className="btn btn-primary" disabled={loading}>
              {loading ? 'Running PyTorch Inference...' : 'Predict Academic Performance'}
            </button>
          </div>
        </form>
      </div>

      {error && <div className="callout callout-warn"><strong>Validation / API Error:</strong> {error}</div>}

      {result && (
        <div className="card">
          <div style={{ display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: 10, marginBottom: 14 }}>
            <h3 className="section-heading" style={{ margin: 0 }}>Prediction Result</h3>
            <span className={riskBadgeClass(result.risk_tier)}>{result.risk_tier}</span>
          </div>

          <div className="kpi-grid">
            <div className="kpi-card">
              <div className="kpi-label">Predicted Final Grade (G3)</div>
              <div className="kpi-value">{result.predicted_g3.toFixed(2)} / 20</div>
              <div className="kpi-sub">{result.predicted_grade_band}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">At-Risk Probability</div>
              <div className="kpi-value">{(result.at_risk_probability * 100).toFixed(1)}%</div>
              <div className="kpi-sub">At-Risk Flag: {result.at_risk_flag ? 'Triggered' : 'Not Triggered'}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">PyTorch Model</div>
              <div className="kpi-value" style={{ fontSize: 18 }}>{result.model_used}</div>
              <div className="kpi-sub">Mode: <code>{result.mode_used}</code></div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Anonymized ID &amp; Latency</div>
              <div className="kpi-value" style={{ fontSize: 18 }}>{result.inference_latency_ms.toFixed(2)} ms</div>
              <div className="kpi-sub">SHA-256 ID: <code>{result.anonymized_group_id}</code></div>
            </div>
          </div>

          <div className={result.at_risk_flag ? 'callout callout-warn' : 'callout callout-success'} style={{ marginBottom: 0 }}>
            <strong>{result.at_risk_flag ? 'Advisor Action Recommended:' : 'Advisor Guidance:'}</strong>{' '}
            {result.recommended_action}
          </div>
        </div>
      )}
    </div>
  )
}
