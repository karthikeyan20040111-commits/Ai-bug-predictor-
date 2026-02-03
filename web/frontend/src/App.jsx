import { BrowserRouter as Router, Routes, Route, Link } from 'react-router-dom';
import Home from './pages/Home';
import RunExperiment from './pages/RunExperiment';
import Results from './pages/Results';
import './styles/main.css';

function App() {
  return (
    <Router>
      <div className="app">
        <header className="header">
          <div className="container">
            <h1 className="logo">
              <Link to="/">🐛 AI Bug Predictor</Link>
            </h1>
            <nav>
              <Link to="/" className="nav-link">Home</Link>
              <Link to="/run-experiment" className="nav-link">Run Experiment</Link>
            </nav>
          </div>
        </header>

        <main className="main">
          <Routes>
            <Route path="/" element={<Home />} />
            <Route path="/run-experiment" element={<RunExperiment />} />
            <Route path="/results/:experimentId" element={<Results />} />
          </Routes>
        </main>

        <footer className="footer">
          <div className="container">
            <p>AI Bug Predictor - Research System for Software Defect Prediction</p>
          </div>
        </footer>
      </div>
    </Router>
  );
}

export default App;
