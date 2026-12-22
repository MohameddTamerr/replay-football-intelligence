import { resolve } from 'node:path';
import { defineConfig } from 'vite';

export default defineConfig({
  build: {
    rollupOptions: {
      input: {
        viewer: resolve(import.meta.dirname, 'index.html'),
        locomotionLab: resolve(import.meta.dirname, 'locomotion-lab.html'),
      },
    },
  },
});
