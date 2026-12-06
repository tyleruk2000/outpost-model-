"""Courses: short lessons over the lab's real screens, with progress kept on the server.

The lessons themselves are content in the web app (`web/src/content/courses/`); the web
app's content test writes `manifest.json` here, the list of courses, lessons and steps
with each do-it step's check, so the server accepts only real ids and runs only
registered checks.
"""
