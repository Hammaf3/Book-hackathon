# AI-Driven Educational Book

This repository contains an educational book about Artificial Intelligence built with Docusaurus, designed to be deployed on GitHub Pages.

## Features

- Comprehensive AI curriculum with chapters, sections, examples, and references
- Professional, engaging content suitable for readers of all levels
- Responsive design optimized for all devices
- Search functionality
- Easy navigation with sidebar organization
- GitHub Pages ready configuration

## Prerequisites

- Node.js version 18 or higher
- npm or yarn package manager

## Installation

1. Clone this repository:
   ```bash
   git clone https://github.com/your-username/ai-edu-book.git
   cd ai-edu-book
   ```

2. Install dependencies:
   ```bash
   npm install
   ```

## Local Development

1. Start the development server:
   ```bash
   npm start
   ```

2. Open your browser to http://localhost:3000 to see the book

3. Edit the markdown files in the `docs` directory to make changes to the content

## Building for Production

To build the static files for deployment:

```bash
npm run build
```

The generated files will be in the `build` directory.

## Deployment to GitHub Pages

### Method 1: Using GitHub Actions (Recommended)

1. Update the `docusaurus.config.js` file with your:
   - `organizationName` (your GitHub username or organization) - currently set to 'farazahmed99'
   - `projectName` (your repository name) - currently set to 'ai-edu-book'
   - `url` (your GitHub Pages URL) - currently set to 'https://farazahmed99.github.io'

2. Create a `.github/workflows/deploy.yml` file with the following content:

```yaml
name: Deploy to GitHub Pages

on:
  push:
    branches: [main]
  workflow_dispatch:

jobs:
  deploy:
    name: Deploy to GitHub Pages
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - uses: actions/setup-node@v3
        with:
          node-version: 18
          cache: npm

      - name: Install dependencies
        run: npm install

      - name: Build website
        run: npm run build

      - name: Deploy to GitHub Pages
        uses: peaceiris/actions-gh-pages@v3
        with:
          github_token: ${{ secrets.GITHUB_TOKEN }}
          publish_dir: ./build
          publish_branch: gh-pages
```

### Method 2: Manual Deployment

1. Build the site:
   ```bash
   npm run build
   ```

2. Push the contents of the `build` directory to the `gh-pages` branch of your repository

## Project Structure

```
ai-edu-book/
├── docs/                 # Markdown files for book content
├── src/
│   └── css/
│       └── custom.css    # Custom styles
├── static/
│   └── img/              # Static images (logo, etc.)
├── blog/                 # Blog posts (optional)
├── docusaurus.config.js  # Docusaurus configuration
├── sidebars.js           # Navigation sidebar configuration
└── package.json          # Dependencies and scripts
```

## Customization

### Adding New Chapters

1. Create a new markdown file in the `docs` directory
2. Add the file to the `sidebars.js` configuration to include it in the navigation

### Styling

Customize the appearance by modifying:
- `src/css/custom.css` for custom styles
- `docusaurus.config.js` for site-wide configuration

### Content Guidelines

- Use markdown syntax for content formatting
- Include code examples where appropriate
- Add images to the `static/img` directory and reference them as `/img/filename.jpg`
- Use frontmatter to set sidebar position and other metadata

## Contributing

1. Fork the repository
2. Create a new branch for your changes
3. Add or modify content in the `docs` directory
4. Update the sidebar configuration if needed
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Support

For support, please open an issue in the GitHub repository.