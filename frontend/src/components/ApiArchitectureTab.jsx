import React from 'react'

export default function ApiArchitectureTab({ health, modelInfo }) {
  return (
    <div>
      <h2 className="section-heading">REST API Integration &amp; System Architecture</h2>

      <div className="grid-2">
        <div className="card">
          <h3 className="section-heading">FastAPI REST Endpoints</h3>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Endpoint</th>
                  <th>Method</th>
                  <th>Purpose</th>
                </tr>
              </thead>
              <tbody>
                <tr><td><code>/health</code></td><td>GET</td><td>Service readiness &amp; loaded PyTorch checkpoints</td></tr>
                <tr><td><code>/model/info</code></td><td>GET</td><td>Model architectures, dataset summary &amp; test metadata</td></tr>
                <tr><td><code>/metrics</code></td><td>GET</td><td>14 optimization trials &amp; 7-model test benchmark</td></tr>
                <tr><td><code>/fairness</code></td><td>GET</td><td>Subgroup metrics &amp; fairness disparity summary</td></tr>
                <tr><td><code>/dataset/summary</code></td><td>GET</td><td>Cohort KPIs, G3 histogram &amp; prior-failure risk</td></tr>
                <tr><td><code>/dataset/sample-test</code></td><td>GET</td><td>Held-out test cohort features for batch screening</td></tr>
                <tr><td><code>/predict</code></td><td>POST</td><td>Single-student prediction (<code>early</code>, <code>early_fair</code>, <code>trajectory</code>)</td></tr>
                <tr><td><code>/predict/batch</code></td><td>POST</td><td>Batch cohort screening (1–500 students, HTTP 422 on invalid/mixed)</td></tr>
              </tbody>
            </table>
          </div>
          <p style={{ marginTop: 12, fontSize: 13 }}>
            Interactive OpenAPI Swagger documentation is available at{' '}
            <a href="/docs" target="_blank" rel="noreferrer"><code>/docs</code></a>.
          </p>
        </div>

        <div className="card">
          <h3 className="section-heading">Development &amp; Production Launch Commands</h3>
          <pre className="code-block">{`# 1. Start FastAPI REST backend (serves API + built React SPA at :8000)
.\\.venv\\Scripts\\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000

# 2. (Optional Dev Mode) Start React Vite dev server with hot reload (:5173)
cd frontend
npm run dev

# 3. Build React production bundle into frontend/dist
cd frontend
npm run build`}</pre>
          <div style={{ marginTop: 14, fontSize: 13 }}>
            <strong>Live Health Payload:</strong>
            <pre className="code-block" style={{ marginTop: 6 }}>
              {JSON.stringify(health || { status: 'connecting...' }, null, 2)}
            </pre>
          </div>
        </div>
      </div>

      {modelInfo && (
        <div className="card">
          <h3 className="section-heading">Loaded PyTorch Model Configurations (<code>artifacts_metadata.json</code>)</h3>
          <pre className="code-block">{JSON.stringify(modelInfo.models, null, 2)}</pre>
        </div>
      )}
    </div>
  )
}
