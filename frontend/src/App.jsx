import React, { useEffect, useState } from 'react'
import {
  Activity,
  BarChart3,
  GraduationCap,
  Scale,
  Server,
  Users,
} from 'lucide-react'
import { apiClient } from './api/client'
import OverviewTab from './components/OverviewTab'
import PredictorTab from './components/PredictorTab'
import BatchTab from './components/BatchTab'
import EvaluationTab from './components/EvaluationTab'
import FairnessTab from './components/FairnessTab'
import ApiArchitectureTab from './components/ApiArchitectureTab'

const TABS = [
  { id: 'overview', label: '1. Overview & Problem', icon: GraduationCap },
  { id: 'predictor', label: '2. Student Predictor', icon: Activity },
  { id: 'batch', label: '3. Batch Risk Screening', icon: Users },
  { id: 'evaluation', label: '4. Optimization & Evaluation', icon: BarChart3 },
  { id: 'fairness', label: '5. Fairness & Limitations', icon: Scale },
  { id: 'api', label: '6. API & Architecture', icon: Server },
]

export default function App() {
  const [activeTab, setActiveTab] = useState('overview')
  const [health, setHealth] = useState(null)
  const [summary, setSummary] = useState(null)
  const [metrics, setMetrics] = useState(null)
  const [fairness, setFairness] = useState(null)
  const [modelInfo, setModelInfo] = useState(null)

  useEffect(() => {
    let mounted = true
    Promise.allSettled([
      apiClient.getHealth(),
      apiClient.getDatasetSummary(),
      apiClient.getMetrics(),
      apiClient.getFairness(),
      apiClient.getModelInfo(),
    ]).then(([h, s, m, f, info]) => {
      if (!mounted) return
      if (h.status === 'fulfilled') setHealth(h.value)
      if (s.status === 'fulfilled') setSummary(s.value)
      if (m.status === 'fulfilled') setMetrics(m.value)
      if (f.status === 'fulfilled') setFairness(f.value)
      if (info.status === 'fulfilled') setModelInfo(info.value)
    })
    return () => {
      mounted = false
    }
  }, [])

  const isOnline = health?.status === 'healthy'

  return (
    <div className="app-shell">
      <header className="top-header">
        <div className="header-inner">
          <div>
            <h1 className="brand-title">Student Academic Performance Prediction System</h1>
            <p className="brand-subtitle">
              PyTorch Deep Learning (Early-Intervention ANN &amp; Trajectory LSTM) + FastAPI + React | UCI Dataset (CC BY 4.0)
            </p>
          </div>
          <div className="status-pill" title="FastAPI REST Backend Status">
            <span className={`status-dot ${isOnline ? 'online' : 'offline'}`} />
            {isOnline ? `FastAPI Connected (${health.models_loaded.length} PyTorch Models)` : 'Connecting to FastAPI...'}
          </div>
        </div>
      </header>

      <nav className="nav-bar" aria-label="Primary Navigation">
        <div className="nav-inner">
          {TABS.map((tab) => {
            const Icon = tab.icon
            return (
              <button
                key={tab.id}
                type="button"
                className={`nav-tab ${activeTab === tab.id ? 'active' : ''}`}
                onClick={() => setActiveTab(tab.id)}
              >
                <Icon size={16} />
                <span>{tab.label}</span>
              </button>
            )
          })}
        </div>
      </nav>

      <main className="main-container">
        {activeTab === 'overview' && <OverviewTab summary={summary} metrics={metrics} />}
        {activeTab === 'predictor' && <PredictorTab />}
        {activeTab === 'batch' && <BatchTab />}
        {activeTab === 'evaluation' && <EvaluationTab metrics={metrics} />}
        {activeTab === 'fairness' && <FairnessTab fairness={fairness} />}
        {activeTab === 'api' && <ApiArchitectureTab health={health} modelInfo={modelInfo} />}
      </main>

      <footer className="footer">
        Student Academic Performance Prediction System • End-to-End Deep Learning Capstone (PyTorch, FastAPI, React) • Advising Support Only
      </footer>
    </div>
  )
}
