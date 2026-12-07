import { useState } from 'react';
import './App.css';

function App() {
  const [image, setImage] = useState(null);
  const [preview, setPreview] = useState(null);
  function handleImage(event) {
    const file = event.target.files[0];

    if (file) {
      setImage(file);
      setPreview(URL.createObjectURL(file));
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
            </div>
          )}
        </div>
      </main>
    </div>
  );
}

export default App;