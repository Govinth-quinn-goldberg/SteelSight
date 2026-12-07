// import { useState } from 'react';
// import './App.css';
// function App() {
//   const [image, setImage] = useState(null);
//   const [preview, setPreview] = useState(null);
//   function handleImage(event) {
//     const file = event.target.files[0];
//     if (file) {
//       setImage(file);
//       setPreview(URL.createObjectURL(file));
//     }
//   }
//   return (
//     <div className="app">
//       <header>
//         <h1>SteelSight</h1>
//         <p>AI-powered steel defect detection</p>
//       </header>
//       <main>
//         <div className="upload-box">
//           <h2>Inspect your steel surface</h2>
//           <p>Upload an image to detect surface defects.</p>
//           <label htmlFor="image-upload" className="upload-button">
//             Choose Image
//           </label>
//           <input
//             id="image-upload"
//             type="file"
//             accept="image/*"
//             onChange={handleImage}
//             hidden
//           />
//           {preview && (
//             <div className="preview">
//               <img src={preview} alt="Steel surface preview" />
//               <p>{image.name}</p>
//             </div>
//           )}
//         </div>
//       </main>
//     </div>
//   );
// }
// export default App;

import { useState } from 'react';
import './App.css';

function App() {
  const [image, setImage] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  function handleImage(event) {
    const file = event.target.files[0];

    if (file) {
      setImage(file);
      setPreview(URL.createObjectURL(file));
      setResult(null);
      setError('');
    }
  }

  async function predictDefect() {
    if (!image) return;

    setLoading(true);
    setError('');
    setResult(null);

    const formData = new FormData();
    formData.append('image', image);

    try {
      const response = await fetch('http://127.0.0.1:5000/predict', {
        method: 'POST',
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.error || 'Prediction failed');
      }

      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="app">
      <header>
        <h1>SteelSight</h1>
        <p>AI-powered steel defect detection</p>
      </header>

      <main>
        <div className="upload-box">
          <h2>Inspect your steel surface</h2>
          <p>Upload an image to detect surface defects.</p>

          <label htmlFor="image-upload" className="upload-button">
            Choose Image
          </label>
          

          <input
            id="image-upload"
            type="file"
            accept="image/*"
            onChange={handleImage}
            hidden
          />

          {preview && (
            <div className="preview">
              <img src={preview} alt="Steel surface preview" />
              <p>{image.name}</p>

              <button onClick={predictDefect} disabled={loading}>
                {loading ? 'Analyzing...' : 'Predict Defect'}
              </button>
            </div>
          )}

          {error && <p className="error">{error}</p>}

          {result && (
            <div className="result">
              <h2>Prediction Result</h2>
              <h3>{result.defect.replaceAll('_', ' ')}</h3>
              <p>Confidence: {result.confidence.toFixed(2)}%</p>
            </div>
          )}
          {result && result.gradcam && (
  <div className="gradcam-result">
    <h2>AI Attention Map</h2>

    <img
      src={`data:image/png;base64,${result.gradcam}`}
      alt="Grad-CAM heatmap"
    />
  </div>
)}
        </div>
      </main>
    </div>
  );
}

export default App;
