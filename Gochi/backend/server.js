require('dotenv').config();
const path = require('path');
const express = require('express');
const cors = require('cors');
const { notFound, errorHandler } = require('./middleware/errorMiddleware');

const app = express();
const PORT = process.env.PORT || 3000;
const rootDir = path.join(__dirname, '..');

// Middlewares base
app.use(cors());
app.use(express.json());
app.use(express.urlencoded({ extended: true }));

// Rutas estaticas del frontend y recursos del proyecto
app.use(express.static(path.join(rootDir, 'Fronted')));
app.use('/pages', express.static(path.join(rootDir, 'pages')));
app.use('/css', express.static(path.join(rootDir, 'css')));
app.use('/js', express.static(path.join(rootDir, 'js')));
app.use('/imagenes', express.static(path.join(rootDir, 'imagenes')));
app.use('/assets', express.static(path.join(rootDir, 'assets')));
app.use('/juegos', express.static(path.join(rootDir, 'Juegos')));

// Endpoint de estado del API
app.get('/api/health', (req, res) => {
  res.json({
    ok: true,
    service: 'GOCHI Backend',
    timestamp: new Date().toISOString(),
  });
});

// Ruta principal -> landing page
app.get('/', (req, res) => {
  res.sendFile(path.join(rootDir, 'Fronted', 'index.html'));
});

// Manejo de rutas no encontradas y errores
app.use(notFound);
app.use(errorHandler);

app.listen(PORT, () => {
  console.log(`GOCHI iniciado en http://localhost:${PORT}`);
});
