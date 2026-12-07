# Fase · Spec (`<NNN-nombre> <idea>`)

Solo definición funcional (**QUÉ y POR QUÉ**): sin código, librerías ni nombres de archivos/funciones. Objetivo: spec concisa (~40–60 líneas, sin tablas redundantes).

1. Lee `docs/constitucion.md`, `docs/architecture.md` y `HANDOFF.md` (si existe).
2. Aclara con el usuario dudas reales de alcance, casos límite no obvios y fuera de alcance (sin inventar requisitos ni decidir por él).
3. Genera `specs/<NNN-nombre>/spec.md` (`Estado: borrador`) con: **Contexto y objetivo**, **Requisitos verificables (`RF-x`)** en EARS en español (`CUANDO...`, `SI... ENTONCES...`, `MIENTRAS...`, `EL SISTEMA...`), **Casos límite no obvios**, **Fuera de alcance** y **Criterios de cierre**.
4. Antes de pedir aprobación, haz una **auto-auditoría QA** breve (ambigüedades, contradicciones, huecos de borde, anti-leakage y alineación con `docs/constitucion.md`) e incluye cualquier duda pendiente como `[NECESITA ACLARACIÓN]`.
