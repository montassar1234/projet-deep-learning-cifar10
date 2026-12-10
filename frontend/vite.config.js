import {defineConfig} from 'vite';
export default defineConfig({server: {port: 5173, proxy: Object.fromEntries(['/predict', '/annotated', '/health', '/examples'].map(path => [path, 'http://127.0.0.1:8000']))}});
