import { useState, useCallback } from 'react'
import './App.css'

const API_URL = 'http://localhost:8000'

function App() {
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState(null)
  const [loading, setLoading] = useState(false)
  const [results, setResults] = useState(null)
  const [error, setError] = useState(null)

  const handleFileChange = (e) => {
    const selectedFile = e.target.files[0]
    if (selectedFile) {
      setFile(selectedFile)
      setPreview(URL.createObjectURL(selectedFile))
      setResults(null)
      setError(null)
    }
  }

  const handleDrop = useCallback((e) => {
    e.preventDefault()
    const droppedFile = e.dataTransfer.files[0]
    if (droppedFile && droppedFile.type.startsWith('image/')) {
      setFile(droppedFile)
      setPreview(URL.createObjectURL(droppedFile))
      setResults(null)
      setError(null)
    }
  }, [])

  const handleDragOver = (e) => {
    e.preventDefault()
  }

  const handleProcess = async () => {
    if (!file) return

    setLoading(true)
    setError(null)

    const formData = new FormData()
    formData.append('file', file)

    try {
      const response = await fetch(`${API_URL}/annotate/full`, {
        method: 'POST',
        body: formData,
      })

      if (!response.ok) {
        throw new Error(`Server error: ${response.status}`)
      }

      const data = await response.json()
      setResults(data)
    } catch (err) {
      setError(err.message || 'Failed to process image')
      console.error('Error:', err)
    } finally {
      setLoading(false)
    }
  }

  const downloadCvatJson = () => {
    if (!results?.cvat_coco) return

    const blob = new Blob([JSON.stringify(results.cvat_coco, null, 2)], {
      type: 'application/json',
    })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `annotations_${file.name.split('.')[0]}.json`
    a.click()
    URL.revokeObjectURL(url)
  }

  const downloadVisualization = () => {
    if (!results?.visualization) return

    const a = document.createElement('a')
    a.href = results.visualization
    a.download = `visualization_${file.name.split('.')[0]}.png`
    a.click()
  }

  const handleReset = () => {
    setFile(null)
    setPreview(null)
    setResults(null)
    setError(null)
  }

  return (
    <div className="app">
      <header className="header">
        <h1>PPMx AI/ML Floor Plan Annotator</h1>
        <p>Upload A Floor Plan</p>
      </header>

      <main className="main">
        {/* Upload Section */}
        {!results && (
          <div
            className={`upload-zone ${file ? 'has-file' : ''}`}
            onDrop={handleDrop}
            onDragOver={handleDragOver}
          >
            {!file ? (
              <>
                <div className="upload-icon">📁</div>
                <p>Drag & drop a floor plan image here</p>
                <p className="upload-or">or</p>
                <label className="upload-button">
                  Browse Files
                  <input
                    type="file"
                    accept="image/*"
                    onChange={handleFileChange}
                    hidden
                  />
                </label>
              </>
            ) : (
              <div className="preview-container">
                <img src={preview} alt="Preview" className="preview-image" />
                <div className="file-info">
                  <span className="file-name">{file.name}</span>
                  <button className="remove-button" onClick={handleReset}>
                    ✕ Remove
                  </button>
                </div>
              </div>
            )}
          </div>
        )}

        {/* Process Button */}
        {file && !results && (
          <button
            className="process-button"
            onClick={handleProcess}
            disabled={loading}
          >
            {loading ? (
              <>
                <span className="spinner"></span>
                Processing...
              </>
            ) : (
              'Start'
            )}
          </button>
        )}

        {/* Error Display */}
        {error && (
          <div className="error-box">
            <span>❌ {error}</span>
            <button onClick={() => setError(null)}>Dismiss</button>
          </div>
        )}

        {/* Results Section */}
        {results && (
          <div className="results">
            <div className="results-header">
              <h2>Detection Complete</h2>
              <button className="reset-button" onClick={handleReset}>
                ← Process Another Image
              </button>
            </div>

            {/* Stats */}
            <div className="stats">
              <div className="stat-card rooms">
                <div className="stat-number">{results.detections.rooms}</div>
                <div className="stat-label">Rooms Detected</div>
              </div>
              <div className="stat-card doorways">
                <div className="stat-number">{results.detections.doorways}</div>
                <div className="stat-label">Doorways Detected</div>
              </div>
            </div>

            {/* Visualization Comparison */}
            <div className="comparison">
              <div className="comparison-item">
                <h3>Original</h3>
                <img src={preview} alt="Original" />
              </div>
              <div className="comparison-item">
                <h3>Annotated</h3>
                <img src={results.visualization} alt="Annotated" />
              </div>
            </div>

            {/* Download Buttons */}
            <div className="downloads">
              <button className="download-button cvat" onClick={downloadCvatJson}>
                Download CVAT Annotations (JSON)
              </button>
              <button className="download-button viz" onClick={downloadVisualization}>
                Download PNG
              </button>
            </div>

            {/* Annotation Details */}
            <details className="details-section">
              <summary>View Raw Detection Data</summary>
              <pre>{JSON.stringify(results.results, null, 2)}</pre>
            </details>
          </div>
        )}
      </main>

      <footer className="footer">
        <p>Capstone II</p>
      </footer>
    </div>
  )
}

export default App
