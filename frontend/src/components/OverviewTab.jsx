import React from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

export default function OverviewTab({ summary, metrics }) {
  const earlyRow = metrics?.test_metrics?.find((m) => m.mode === 'early' && m.model_name.includes('PyTorch'))
  const trajRow = metrics?.test_metrics?.find((m) => m.mode === 'trajectory' && m.model_name.includes('PyTorch'))

  return (
    <div>
      <h2 className="section-heading">Problem Identification &amp; Measurable Success Criteria</h2>
      <div className="callout callout-info">
        <strong>Genuine Problem:</strong> Secondary school advisors often detect academic failure only after mid-year or
        final exams, when remediation options are narrow. Using historical, anonymized academic and behavioral records,
        this system predicts both <strong>continuous final grades (G3, 0–20 scale)</strong> and{' '}
        <strong>at-risk failure probability (G3 &lt; 10.0)</strong> across two operational stages:{' '}
        <strong>Early Intervention</strong> (at intake, without prior grades) and{' '}
        <strong>Mid-Year Trajectory</strong> (incorporating Period 1 &amp; Period 2 grades).
      </div>

      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">Dataset Enrollments</div>
          <div className="kpi-value">{summary ? summary.total_records.toLocaleString() : '1,044'}</div>
          <div className="kpi-sub">
            {summary ? `${summary.unique_students} anonymized unique students` : 'Math & Portuguese (CC BY 4.0)'}
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">At-Risk Prevalence</div>
          <div className="kpi-value">{summary ? `${(summary.at_risk_rate * 100).toFixed(1)}%` : '22.0%'}</div>
          <div className="kpi-sub">Final Grade G3 &lt; 10.0 threshold</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Early ANN Test ROC-AUC</div>
          <div className="kpi-value">{earlyRow ? earlyRow.roc_auc.toFixed(3) : '0.772'}</div>
          <div className="kpi-sub">
            {earlyRow ? `MAE: ${earlyRow.mae.toFixed(2)} | Zero G1/G2 leakage` : 'Intake prediction'}
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Trajectory LSTM Test AUC</div>
          <div className="kpi-value">{trajRow ? trajRow.roc_auc.toFixed(3) : '0.964'}</div>
          <div className="kpi-sub">
            {trajRow ? `RMSE: ${trajRow.rmse.toFixed(2)} | R²: ${trajRow.r2.toFixed(3)}` : 'Mid-year prediction'}
          </div>
        </div>
      </div>

      {summary ? (
        <div className="grid-2">
          <div className="card">
            <h3 className="section-heading">Final Grade (G3) Distribution by Subject</h3>
            <ResponsiveContainer width="100%" height={300}>
              <BarChart data={summary.grade_distribution}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="grade" />
                <YAxis />
                <Tooltip />
                <Legend />
                <ReferenceLine x={10} stroke="#dc2626" strokeDasharray="4 4" label="Pass (10)" />
                <Bar dataKey="Math" fill="#1d4ed8" radius={[3, 3, 0, 0]} />
                <Bar dataKey="Portuguese" fill="#0f766e" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="card">
            <h3 className="section-heading">At-Risk Rate (%) by Prior Class Failures</h3>
            <ResponsiveContainer width="100%" height={300}>
              <BarChart data={summary.risk_by_failures}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="failures" />
                <YAxis unit="%" />
                <Tooltip formatter={(val) => `${val}%`} />
                <Legend />
                <Bar dataKey="Math" fill="#1d4ed8" radius={[3, 3, 0, 0]} />
                <Bar dataKey="Portuguese" fill="#0f766e" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      ) : (
        <div className="card">Loading dataset charts from FastAPI `/dataset/summary`...</div>
      )}

      <div className="card">
        <h3 className="section-heading">Target Users, Objectives &amp; Measurable Outcomes</h3>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Stakeholder</th>
                <th>Decision Supported</th>
                <th>Operational Mode</th>
                <th>Key Indicator &amp; Safeguard</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Academic Advisors &amp; Counselors</td>
                <td>Early outreach &amp; study-skill coaching before term exams</td>
                <td>Early-Intervention ANN (<code>early</code> / <code>early_fair</code>)</td>
                <td>At-risk probability + recommended advisor action (non-punitive)</td>
              </tr>
              <tr>
                <td>Course Instructors &amp; Tutors</td>
                <td>Mid-year tutoring allocation based on Period 1–2 momentum</td>
                <td>Academic Trajectory Bi-LSTM (<code>trajectory</code>)</td>
                <td>Predicted G3 (0–20), Erasmus grade band, ROC-AUC 0.964</td>
              </tr>
              <tr>
                <td>Institutional Leadership</td>
                <td>Cohort risk triage &amp; subgroup equity auditing</td>
                <td>Batch Screening &amp; Fairness Audit</td>
                <td>Demographic parity, equal opportunity, and FPR gaps across groups</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}
