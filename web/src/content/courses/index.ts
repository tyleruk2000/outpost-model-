/** Every course, in the order Courses lists them. */
import type { Course } from "./types";
import { writesCourse } from "./writes";

export const COURSES: readonly Course[] = [writesCourse];

export function courseById(id: string | undefined): Course | undefined {
  return COURSES.find(course => course.id === id);
}

/** The course the start screen and the first-steps strip follow. */
export const FIRST_COURSE: Course = writesCourse;
