#pragma once
#ifndef CMDR_GL_SHIM_H
#define CMDR_GL_SHIM_H

#include <cstddef>
#include <cstdint>

typedef unsigned int   GLenum;
typedef unsigned char  GLboolean;
typedef unsigned int   GLbitfield;
typedef void           GLvoid;
typedef signed char    GLbyte;
typedef short          GLshort;
typedef int            GLint;
typedef unsigned char  GLubyte;
typedef unsigned short GLushort;
typedef unsigned int   GLuint;
typedef int            GLsizei;
typedef float          GLfloat;
typedef float          GLclampf;
typedef double         GLdouble;
typedef double         GLclampd;
typedef char           GLchar;
typedef ptrdiff_t      GLintptr;
typedef ptrdiff_t      GLsizeiptr;

#define GL_FALSE                 0
#define GL_TRUE                  1
#define GL_NO_ERROR              0
#define GL_TRIANGLES             0x0004
#define GL_LINES                 0x0001
#define GL_POINTS                0x0000
#define GL_DEPTH_TEST            0x0B71
#define GL_BLEND                 0x0BE2
#define GL_CULL_FACE             0x0B44
#define GL_SRC_ALPHA             0x0302
#define GL_ONE_MINUS_SRC_ALPHA   0x0303
#define GL_UNPACK_ALIGNMENT      0x0CF5
#define GL_TEXTURE_2D            0x0DE1
#define GL_UNSIGNED_BYTE         0x1401
#define GL_UNSIGNED_INT          0x1405
#define GL_FLOAT                 0x1406
#define GL_RED                   0x1903
#define GL_RGB                   0x1907
#define GL_RGBA                  0x1908
#define GL_NEAREST               0x2600
#define GL_LINEAR                0x2601
#define GL_TEXTURE_MAG_FILTER    0x2800
#define GL_TEXTURE_MIN_FILTER    0x2801
#define GL_TEXTURE_WRAP_S        0x2802
#define GL_TEXTURE_WRAP_T        0x2803
#define GL_REPEAT                0x2901
#define GL_CLAMP_TO_EDGE         0x812F
#define GL_TEXTURE0              0x84C0
#define GL_ARRAY_BUFFER          0x8892
#define GL_ELEMENT_ARRAY_BUFFER  0x8893
#define GL_STATIC_DRAW           0x88E4
#define GL_DYNAMIC_DRAW          0x88E8
#define GL_FRAGMENT_SHADER       0x8B30
#define GL_VERTEX_SHADER         0x8B31
#define GL_COMPILE_STATUS        0x8B81
#define GL_LINK_STATUS           0x8B82
#define GL_INFO_LOG_LENGTH       0x8B84
#define GL_COLOR_BUFFER_BIT      0x00004000
#define GL_DEPTH_BUFFER_BIT      0x00000100
#define GLEW_OK                  0

#define CMDR_GL_NOOP(name) template <class... A> inline void name(A...) {}
CMDR_GL_NOOP(glGenTextures)        CMDR_GL_NOOP(glBindTexture)       CMDR_GL_NOOP(glTexParameteri)
CMDR_GL_NOOP(glTexImage2D)         CMDR_GL_NOOP(glTexSubImage2D)     CMDR_GL_NOOP(glGenerateMipmap)
CMDR_GL_NOOP(glPixelStorei)        CMDR_GL_NOOP(glDeleteTextures)    CMDR_GL_NOOP(glActiveTexture)
CMDR_GL_NOOP(glGenVertexArrays)    CMDR_GL_NOOP(glBindVertexArray)   CMDR_GL_NOOP(glDeleteVertexArrays)
CMDR_GL_NOOP(glGenBuffers)         CMDR_GL_NOOP(glBindBuffer)        CMDR_GL_NOOP(glDeleteBuffers)
CMDR_GL_NOOP(glBufferData)         CMDR_GL_NOOP(glBufferSubData)
CMDR_GL_NOOP(glVertexAttribPointer) CMDR_GL_NOOP(glEnableVertexAttribArray) CMDR_GL_NOOP(glDisableVertexAttribArray)
CMDR_GL_NOOP(glDrawElements)       CMDR_GL_NOOP(glDrawArrays)
CMDR_GL_NOOP(glEnable)             CMDR_GL_NOOP(glDisable)           CMDR_GL_NOOP(glBlendFunc)
CMDR_GL_NOOP(glDepthMask)          CMDR_GL_NOOP(glPointSize)         CMDR_GL_NOOP(glLineWidth)
CMDR_GL_NOOP(glUseProgram)         CMDR_GL_NOOP(glUniform1i)         CMDR_GL_NOOP(glUniform1f)
CMDR_GL_NOOP(glUniform3f)          CMDR_GL_NOOP(glUniform3fv)        CMDR_GL_NOOP(glUniform4f)
CMDR_GL_NOOP(glUniformMatrix4fv)   CMDR_GL_NOOP(glClear)             CMDR_GL_NOOP(glClearColor)
CMDR_GL_NOOP(glViewport)
#undef CMDR_GL_NOOP

inline GLenum glGetError() { return GL_NO_ERROR; }
inline GLenum glewInit()   { return GLEW_OK; }
inline GLint  glGetUniformLocation(GLuint, const GLchar*) { return -1; }
inline GLuint glCreateProgram() { return 0; }
inline GLuint glCreateShader(GLenum) { return 0; }

#endif
