# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

This is a Spec-Driven Development (SDD) framework project located in the `book-H` directory. The framework provides a structured approach to software development with specifications, plans, tasks, and architectural decision records.

## Project Structure

- `book-H/` - Main SDD framework project
  - `.specify/` - Contains templates, scripts, and memory (constitution)
    - `.specify/memory/constitution.md` — Project principles
    - `.specify/templates/` — Template files for specs, plans, tasks, ADRs, PHRs
    - `.specify/scripts/powershell/` — PowerShell scripts for project management
  - `CLAUDE.md` — Guidance for AI assistants working with this codebase
  - `specs/<feature>/spec.md` — Feature requirements (when present)
  - `specs/<feature>/plan.md` — Architecture decisions (when present)
  - `specs/<feature>/tasks.md` — Testable tasks with cases (when present)
  - `history/prompts/` — Prompt History Records (when present)
  - `history/adr/` — Architecture Decision Records (when present)
- `sp/` - Contains slash command definitions for the SDD workflow
  - `sp.adr.md`, `sp.specify.md`, `sp.plan.md`, `sp.tasks.md`, etc.

## Key Development Commands

The SDD framework uses various slash commands for different development activities:

### Specification and Planning
- `sp.specify.md` - Create and manage feature specifications
- `sp.plan.md` - Generate architectural plans
- `sp.tasks.md` - Create testable task lists
- `sp.clarify.md` - Clarify requirements and constraints

### Implementation and Execution
- `sp.implement.md` - Implementation guidance
- `sp.analyze.md` - Code analysis and review
- `sp.checklist.md` - Development checklists
- `sp.git.commit_pr.md` - Git commit and PR guidelines

### Documentation and Records
- `sp.adr.md` - Create Architecture Decision Records
- `sp.phr.md` - Create Prompt History Records
- `sp.constitution.md` - Project constitution guidelines

### Setup Scripts (PowerShell)
- `check-prerequisites.ps1` - Verify system prerequisites
- `create-new-feature.ps1` - Scaffold new features
- `setup-plan.ps1` - Initialize planning files
- `update-agent-context.ps1` - Update agent context

## Development Workflow

1. **Specification Phase**: Use `sp.specify.md` to define feature requirements
2. **Planning Phase**: Use `sp.plan.md` to create architectural plans
3. **Tasking Phase**: Use `sp.tasks.md` to break down work into testable tasks
4. **Implementation**: Use `sp.implement.md` for coding guidance
5. **Documentation**: Use `sp.adr.md` for architectural decisions and `sp.phr.md` for prompt history

## Key Concepts

- **Spec-Driven Development (SDD)**: Development approach starting with clear specifications
- **Prompt History Records (PHRs)**: Automatic recording of user inputs and AI responses
- **Architecture Decision Records (ADRs)**: Documentation of significant architectural decisions
- **Test-First Approach**: TDD mandatory with red-green-refactor cycles
- **CLI Interface**: Every functionality exposed via command-line interface

## Templates and Standards

The project uses standardized templates for consistency:
- `spec-template.md` - Standardized specification format
- `plan-template.md` - Architectural planning format
- `tasks-template.md` - Testable task breakdown format
- `adr-template.md` - Architecture decision record format
- `phr-template.prompt.md` - Prompt history record format