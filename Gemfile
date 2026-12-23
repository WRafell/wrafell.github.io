source "https://rubygems.org"

# Matches the GitHub Pages build environment for local previews:
#   bundle install && bundle exec jekyll serve
gem "github-pages", group: :jekyll_plugins
gem "webrick"

# No longer bundled with Ruby >= 3.4; needed by Jekyll 3.9 for local builds only.
gem "csv"
gem "base64"
gem "bigdecimal"
gem "logger"

# Liquid 4.0.3 (pinned by github-pages) still calls the taint API that Ruby 3.2
# removed. Restore it as no-ops so local builds work; GitHub Pages is unaffected.
unless Object.method_defined?(:tainted?)
  ::Object.class_eval do
    def tainted? = false
    def taint = self
    def untaint = self
  end
end
